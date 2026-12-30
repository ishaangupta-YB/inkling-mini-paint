"""The session must outlive every open request, whatever ends the run: an error, or SIGTERM. No network."""
import os
import signal
import sys
import threading
import time
import types as kinds
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fireworks.training.sdk import types as _  # noqa: F401,E402  loaded first, so that the requests start at once

import free  # noqa: E402


class Fake:
    """Stands for both the service and the sampler: a sample takes a second, and notes whether the session was still there."""

    training_session_name, alive, late, done = "fake", True, 0, 0

    def sample(self, **_):
        def result():
            time.sleep(1)
            self.late += not self.alive
            self.done += 1
            return kinds.SimpleNamespace(sequences=[])

        return kinds.SimpleNamespace(result=result)

    def delete_training_session(self):
        self.alive = False

    def close(self):
        pass


def scene(end):
    run, fake = free.FreeRun(), Fake()
    run.service = run.sampler = fake
    run.stops = []
    free.check = lambda when: None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    signal.signal(signal.SIGINT, signal.default_int_handler)
    pool = ThreadPoolExecutor(4)
    try:
        jobs = [pool.submit(run.ask, [1], 1, 8) for _ in range(12)]
        time.sleep(0.3)
        end()
        [j.result() for j in jobs]
    except (KeyboardInterrupt, ValueError):
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        run.__exit__()
    assert not fake.alive and fake.late == 0 and fake.done == 4, vars(fake)


def broken():
    raise ValueError("a bug of ours")


if __name__ == "__main__":
    scene(broken)
    scene(lambda: (os.kill(os.getpid(), signal.SIGTERM), time.sleep(1)))
    print("both endings waited for the open requests")
