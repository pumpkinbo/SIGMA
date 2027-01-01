from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Mapping, Optional

def _parse_scalar(value: str) -> Any:
    raw = value.strip().strip("'").strip('"')
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw

def load_runtime_config(path: Any) -> dict[str, Any]:

    target = Path(path)
    config: dict[str, Any] = {}
    if not target.is_file():
        return config
    for line in target.read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if not text or ":" not in text:
            continue
        key, value = text.split(":", 1)
        config[key.strip()] = _parse_scalar(value)
    return config

class JobManager:
    def __init__(
        self,
        script_dir: Any,
        cfg: Optional[Mapping[str, Any]] = None,
        *,
        is_use_timestamp: bool = False,
    ) -> None:
        self.script_dir = Path(script_dir)
        self.cfg = dict(cfg or {})
        self.logger = logging.getLogger("job_manager_v2")

        self.max_concurrent_jobs = int(self.cfg.get("max_concurrent_jobs", os.cpu_count() or 1))
        if self.max_concurrent_jobs < 1:
            raise ValueError("max_concurrent_jobs must be positive")

        self.max_launches_per_cycle = int(self.cfg.get("max_launches_per_cycle", self.max_concurrent_jobs))
        if self.max_launches_per_cycle < 1:
            raise ValueError("max_launches_per_cycle must be positive")

        self.job_strategy = str(self.cfg.get("job_strategy", "sequential"))
        self.refresh_time = float(self.cfg.get("refresh_time", 10))
        self.is_use_timestamp = bool(is_use_timestamp)
        self.is_gen_debug = bool(self.cfg.get("is_gen_debug", False))

        self.memory_guard_enabled = bool(self.cfg.get("memory_guard_enabled", True))
        self.min_available_memory_gb = float(self.cfg.get("min_available_memory_gb", 0.0))
        self.min_available_memory_percent = float(self.cfg.get("min_available_memory_percent", 0.0))
        self.critical_available_memory_gb = float(self.cfg.get("critical_available_memory_gb", 0.0))
        self.critical_available_memory_percent = float(
            self.cfg.get("critical_available_memory_percent", 0.0)
        )
        self.terminate_on_critical_memory = bool(self.cfg.get("terminate_on_critical_memory", False))
        self._last_memory_guard_log = 0.0

        self.running_procs: list[tuple[subprocess.Popen, str]] = []
        for state in ("queue", "running", "success", "fail"):
            self._path(state).mkdir(parents=True, exist_ok=True)

    def _path(self, state: str, filename: str = "") -> Path:
        return self.script_dir / state / filename

    def _next_job(self) -> Optional[str]:
        jobs = sorted(path.name for path in self._path("queue").glob("*.sh") if path.is_file())
        if not jobs:
            return None
        if self.job_strategy == "random":
            return random.choice(jobs)
        return jobs[0]

    @staticmethod
    def _memory_status() -> Optional[tuple[int, int]]:
        values: dict[str, int] = {}
        try:
            with Path("/proc/meminfo").open("r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0] in {"MemTotal:", "MemAvailable:"}:
                        values[parts[0].rstrip(":")] = int(parts[1]) * 1024
        except OSError:
            return None
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        if not total or available is None:
            return None
        return total, available

    def _memory_threshold_bytes(self, *, critical: bool = False) -> int:
        if critical:
            gb = self.critical_available_memory_gb
            percent = self.critical_available_memory_percent
        else:
            gb = self.min_available_memory_gb
            percent = self.min_available_memory_percent

        status = self._memory_status()
        total = status[0] if status else 0
        by_gb = int(max(0.0, gb) * 1024**3)
        by_percent = int(total * max(0.0, percent) / 100.0)
        return max(by_gb, by_percent)

    def _has_enough_memory_to_launch(self) -> bool:
        if not self.memory_guard_enabled:
            return True
        status = self._memory_status()
        if status is None:
            return True

        total, available = status
        threshold = self._memory_threshold_bytes()
        if threshold <= 0 or available >= threshold:
            return True

        now = time.monotonic()
        if now - self._last_memory_guard_log >= 30.0:
            self.logger.warning(
                "memory guard paused launches: available=%.2fGB total=%.2fGB threshold=%.2fGB",
                available / 1024**3,
                total / 1024**3,
                threshold / 1024**3,
            )
            self._last_memory_guard_log = now
        return False

    def _launch(self, job: str) -> None:
        source = self._path("queue", job)
        running = self._path("running", job)
        log_path = self._path("running", f"{Path(job).stem}.log")
        shutil.move(str(source), str(running))
        running.chmod(0o755)
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                ["/bin/bash", str(running)],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.running_procs.append((process, job))
        self.logger.info("launched %s pid=%s log=%s", job, process.pid, log_path)

    @staticmethod
    def _children(pid: int) -> list[int]:
        path = Path(f"/proc/{pid}/task/{pid}/children")
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            return []
        return [int(item) for item in text.split()] if text else []

    @classmethod
    def _process_tree(cls, pid: int) -> list[int]:
        seen: set[int] = set()
        stack = [pid]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(cls._children(current))
        return list(seen)

    @staticmethod
    def _rss_bytes(pid: int) -> int:
        try:
            for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return 0
        return 0

    def _job_rss_bytes(self, process: subprocess.Popen) -> int:
        return sum(self._rss_bytes(pid) for pid in self._process_tree(process.pid))

    def _terminate_job(self, process: subprocess.Popen, job: str, reason: str) -> None:
        log_path = self._path("running", f"{Path(job).stem}.log")
        try:
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(f"\n[job_manager_v2] terminating {job}: {reason}\n")
        except OSError:
            pass

        self.logger.warning("terminating %s pid=%s: %s", job, process.pid, reason)
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            process.terminate()

        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except ProcessLookupError:
                return
            except OSError:
                process.kill()
            process.wait(timeout=10)

    def _enforce_memory_guard(self) -> None:
        if not self.memory_guard_enabled or not self.terminate_on_critical_memory:
            return
        status = self._memory_status()
        if status is None or not self.running_procs:
            return

        total, available = status
        threshold = self._memory_threshold_bytes(critical=True)
        if threshold <= 0 or available >= threshold:
            return

        candidates = [
            (self._job_rss_bytes(process), process, job)
            for process, job in self.running_procs
            if process.poll() is None
        ]
        if not candidates:
            return

        rss, process, job = max(candidates, key=lambda item: item[0])
        self._terminate_job(
            process,
            job,
            (
                f"critical low memory available={available / 1024**3:.2f}GB "
                f"total={total / 1024**3:.2f}GB threshold={threshold / 1024**3:.2f}GB "
                f"job_rss={rss / 1024**3:.2f}GB"
            ),
        )

    def terminate_all_jobs(self, reason: str) -> None:
        live_jobs = [
            (process, job)
            for process, job in self.running_procs
            if process.poll() is None
        ]
        if not live_jobs:
            return
        self.logger.warning("terminating all running jobs: %s", reason)
        for process, job in live_jobs:
            self._terminate_job(process, job, reason)
        self._check_finished()

    def _gen_debug_config(self, job_script_path: Path) -> None:
        try:
            command = ""
            for line in reversed(job_script_path.read_text(encoding="utf-8").splitlines()):
                text = line.strip()
                if not text or text.startswith("#") or text.startswith("echo "):
                    continue
                try:
                    first_token = shlex.split(text)[0]
                except (IndexError, ValueError):
                    continue
                if "python" in Path(first_token).name:
                    command = text
                    break
            if not command:
                return

            tokens = shlex.split(command)
            params: dict[str, Any] = {}
            i = 1
            while i < len(tokens):
                token = tokens[i]
                if token.startswith("--"):
                    name = token[2:].replace("-", "_")
                    if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                        params[name] = _parse_scalar(tokens[i + 1])
                        i += 2
                    else:
                        params[name] = True
                        i += 1
                else:
                    i += 1

            debug_path = self._path("fail", f"{job_script_path.name}.yml")
            with debug_path.open("w", encoding="utf-8") as handle:
                for key in sorted(params):
                    handle.write(f"{key}: {params[key]}\n")
            self.logger.info("generated debug config: %s", debug_path)
        except Exception as exc:
            self.logger.error("failed to generate debug config for %s: %s", job_script_path, exc)

    def _check_finished(self) -> None:
        still_running: list[tuple[subprocess.Popen, str]] = []
        for process, job in self.running_procs:
            if process.poll() is None:
                still_running.append((process, job))
                continue

            target_state = "success" if process.returncode == 0 else "fail"
            timestamp = time.strftime("%Y%m%d_%H%M%S") if self.is_use_timestamp else ""
            suffix = f"_{timestamp}" if timestamp else ""
            base = Path(job).stem
            running_job = self._path("running", job)
            running_log = self._path("running", f"{base}.log")
            job_target = self._path(target_state, f"{base}{suffix}.sh")
            log_target = self._path(target_state, f"{base}{suffix}.log")

            if process.returncode != 0 and self.is_gen_debug and running_job.exists():
                self._gen_debug_config(running_job)
            if running_job.exists():
                shutil.move(str(running_job), str(job_target))
            if running_log.exists():
                shutil.move(str(running_log), str(log_target))
            self.logger.info("finished %s returncode=%s -> %s", job, process.returncode, target_state)

        self.running_procs = still_running

    def run_until_done(self) -> None:
        while True:
            self._check_finished()
            self._enforce_memory_guard()
            self._check_finished()

            launches_this_cycle = 0
            while len(self.running_procs) < self.max_concurrent_jobs:
                if launches_this_cycle >= self.max_launches_per_cycle:
                    break
                if not self._has_enough_memory_to_launch():
                    break
                job = self._next_job()
                if job is None:
                    break
                self._launch(job)
                launches_this_cycle += 1

            self._check_finished()
            if not any(self._path("queue").glob("*.sh")) and not self.running_procs:
                break
            time.sleep(max(0.0, self.refresh_time))

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Job Manager v2 with memory protection.")
    parser.add_argument("--script-dir", "--script_dir", default="./lib_job/jobs")
    parser.add_argument("--runtime-config", "--runtime_config_dir", default="./runtime_config.yml")
    parser.add_argument("--is-use-timestamp", "--is_use_timestamp", action="store_true")
    return parser

def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        filename="job_manager_v2.log",
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
        filemode="a",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger("").addHandler(console)

    args = build_parser().parse_args(argv)
    cfg = load_runtime_config(args.runtime_config)
    manager = JobManager(args.script_dir, cfg, is_use_timestamp=args.is_use_timestamp)

    logging.info(
        "Job Manager v2 started. Max concurrent jobs: %s. Refresh: %ss.",
        manager.max_concurrent_jobs,
        manager.refresh_time,
    )
    logging.info(
        "Memory guard: enabled=%s min=%.2fGB/%.2f%% critical=%.2fGB/%.2f%% terminate=%s.",
        manager.memory_guard_enabled,
        manager.min_available_memory_gb,
        manager.min_available_memory_percent,
        manager.critical_available_memory_gb,
        manager.critical_available_memory_percent,
        manager.terminate_on_critical_memory,
    )

    try:
        manager.run_until_done()
    except KeyboardInterrupt:
        logging.warning("Job Manager v2 interrupted; terminating launched jobs.")
        manager.terminate_all_jobs("job manager interrupted by Ctrl+C")
        return 130
    logging.info("All jobs processed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
