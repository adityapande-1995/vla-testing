"""Run a command on a rented Google Colab GPU from this machine, and follow it as it goes.

Needs Google's `colab` command, signed in. Uses nothing outside Python's standard library.

    gpu = Colab("my-project", files=[Path("train.py")])
    try:
        gpu.start()
        gpu.run(["python3", "-u", "/content/train.py"], limit=3600, on_line=print)
        gpu.download("/content/last.pt", Path("last.pt"))
    finally:
        gpu.finish()

To keep results as they are made, in case the machine is lost: have the command print a line after saving each
file, and call download() from on_line when that line arrives.
"""

import os, re, subprocess, sys, tempfile, time
from pathlib import Path


class Colab:
    home = code = "/content"  # where things go on the Colab machine

    def __init__(self, session, gpu="T4", keep=False, files=(), env=None, stop_hint=None):
        """session: a name only this project uses, as finish() turns off whatever has that name.
        keep: leave the GPU on at the end. files: uploaded to `code` by start(). env: extra environment
        variables for commands. stop_hint: the command to suggest when the GPU is left on."""
        self.session, self.gpu, self.keep = session, gpu, keep
        self.files, self.env = [Path(f) for f in files], dict(env or {})
        self.stop_hint = stop_hint or f"colab stop -s {session}"
        self.poll = float(os.environ.get("VLA_POLL", 8))  # seconds between looks at a run
        self.label = f"Colab {gpu}"

    def cli(self, *args, stdin=None, timeout=120):
        r = subprocess.run(["colab", *args], input=stdin, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr

    def running(self):
        """True or False, or None if Colab could not be asked (e.g. signed out)."""
        r = subprocess.run(
            ["colab", "sessions"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120
        )
        return None if r.returncode else f"[{self.session}]" in r.stdout + r.stderr

    def start(self):
        on = self.running()
        if on is None:
            sys.exit("Can't reach Colab. Run `colab sessions` in a terminal and sign in if asked.")
        if not on:
            print(f"starting {self.gpu}...", flush=True)
            out = self.cli("new", "-s", self.session, "--gpu", self.gpu, timeout=300)
            if "READY" not in out:
                sys.exit("Could not start the GPU:\n" + out[-1500:])
        for f in self.files:
            out = self.cli("upload", "-s", self.session, str(f), f"{self.code}/{f.name}")
            if "Uploaded" not in out:
                sys.exit("Upload failed:\n" + out[-1500:])

    def run(self, cmd, limit, on_line=lambda line: None):
        """Start cmd detached on the VM and follow its log, so a dropped connection doesn't end the run.
        Calls on_line for every line cmd prints, as it appears, and returns the whole output. cmd is stopped
        after `limit` seconds."""
        log = f"/content/vla-{time.time_ns()}.log"
        inner = '"$@" > "$LOG" 2> "$LOG.err"; c=$?; [ $c = 0 ] || tail -c 3000 "$LOG.err" >> "$LOG"; echo; echo "VLA_EXIT $c" >> "$LOG"'
        code = (
            "import os, subprocess\n"
            f"if not os.path.exists({log!r}):\n"  # so that retrying can't start it twice
            f"    open({log!r}, 'w').close()\n"
            f"    subprocess.Popen(['bash', '-c', {inner!r}, 'vla', 'timeout', '{limit}', *{cmd!r}], stdin=subprocess.DEVNULL,\n"
            f"        stdout=subprocess.DEVNULL, start_new_session=True, env={{**os.environ, **{ {**self.env, 'LOG': log}!r}}})\n"
            "print('LAUNCHED')\n"
        )
        for attempt in range(4):
            out = self.cli("exec", "-s", self.session, "--timeout", "60", stdin=code)
            if "LAUNCHED" in out:
                break
            time.sleep(5 * attempt)
        else:
            sys.exit("Could not start the command on the VM:\n" + out[-1500:])
        # Colab reclaims machines whose notebook kernel is idle, and a detached command doesn't count as
        # activity. So keep a cell running in the kernel until the command is done.
        hold = (
            "import time  # VLA_HOLD\n"
            f"_end = time.time() + {limit}\n"
            f"while time.time() < _end and 'VLA_EXIT ' not in open({log!r}).read(): time.sleep(3)\n"
        )
        holder = None
        seen, misses, deadline = "", 0, time.time() + limit + 120
        with tempfile.TemporaryDirectory() as d:
            while time.time() < deadline:
                if holder is None or holder.poll() is not None:  # first time, or its connection dropped
                    holder = subprocess.Popen(
                        ["colab", "exec", "-s", self.session, "--timeout", "0"],
                        text=True,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    holder.stdin.write(hold)
                    holder.stdin.close()
                copy = Path(d) / "log"
                copy.unlink(missing_ok=True)
                try:
                    self.cli("download", "-s", self.session, log, str(copy), timeout=60)
                except subprocess.TimeoutExpired:
                    pass
                if copy.exists():
                    misses, text = 0, copy.read_text(errors="replace")
                    text = text[: text.rfind("\n") + 1]  # whole lines only
                    for line in text[len(seen) :].splitlines():
                        on_line(line)
                    seen = text
                    if re.search(r"^VLA_EXIT \d+$", seen, re.M):
                        try:
                            holder.wait(20)
                        except subprocess.TimeoutExpired:
                            holder.kill()
                        return seen
                else:
                    misses += 1
                    if misses >= 15:
                        holder.kill()
                        sys.exit("Lost contact with the Colab machine")
                time.sleep(self.poll)
        sys.exit("Timed out:\n" + seen[-1500:])

    def download(self, remote, local, timeout=120):
        """Copy a file from the VM, trying three times. Returns whether it worked. An older copy at `local` is
        only replaced by a finished download. Allow a longer timeout for big files."""
        local = Path(local)
        part = local.with_name(f"part-{local.name}")
        for _ in range(3):
            part.unlink(missing_ok=True)
            try:
                self.cli("download", "-s", self.session, remote, str(part), timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
            if part.exists():
                part.replace(local)
                return True
            time.sleep(3)
        part.unlink(missing_ok=True)
        return False

    def finish(self):
        if self.keep:
            print(f"GPU left ON. Stop it with: {self.stop_hint}")
        else:
            self.stop()

    def stop(self):
        self.cli("stop", "-s", self.session)
        if self.running() is False:
            print("GPU is off.")
        else:
            print(f"WARNING: could not confirm the GPU is off! Run: colab stop -s {self.session}")
