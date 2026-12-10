import sys
import os
import traceback
from spamshield.desktop_app import run

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        log_path = os.path.join(os.environ.get("TEMP", "."), "SpamShieldAI-self-test.log")
        try:
            from spamshield.database import Database
            from spamshield.inference import LocalDetector
            detectors = [LocalDetector(name) for name in ("sms", "email", "url")]
            if not all(x.available for x in detectors):
                raise RuntimeError("One or more local models did not load: " + repr([x.available for x in detectors]))
            Database().stats()
            with open(log_path, "w", encoding="utf-8") as log:
                log.write("OK\n")
            raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            with open(log_path, "w", encoding="utf-8") as log:
                log.write(traceback.format_exc())
            raise SystemExit(2)
    run()
