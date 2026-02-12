import csv
import os
import time
from typing import List, Optional

# Adjust this import to where your Myo class lives
from .hardware import Myo, emg_mode

LABELS = ["neutral", "north", "south", "east", "west", "fist"]


class RawMyoCsvRecorder:
    """
    RAW-mode recorder with:
      - non-blocking serial read via timeout (prevents hangs)
      - continuous event pumping during rest/record
      - countdown printing
      - streaming CSV writes
    """

    def __init__(
        self,
        output_csv: str,
        session_id: Optional[str] = None,
        labels: List[str] = LABELS,
        flush_every: int = 200,  # about once/sec at 200Hz
        serial_timeout_s: float = 0.1,
    ):
        if not output_csv:
            raise ValueError("output_csv not specified!")

        self.output_csv = output_csv
        self.session_id = session_id or time.strftime("%Y-%m-%d_%H%M%S")
        self.labels = labels
        self.flush_every = max(1, int(flush_every))
        self.serial_timeout_s = float(serial_timeout_s)

        self.segment_id = 0
        self.sample_index = 0
        self.current_label = "unlabeled"

        self._recording_enabled = False
        self.frames_written = 0
        self.bad_frames = 0

        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        new_file = not os.path.exists(output_csv)

        self._f = open(output_csv, "a", newline="")
        self._w = csv.writer(self._f)
        if new_file:
            self._w.writerow(
                [
                    "timestamp",
                    "session_id",
                    "segment_id",
                    "sample_index",
                    "label",
                    "ch1",
                    "ch2",
                    "ch3",
                    "ch4",
                    "ch5",
                    "ch6",
                    "ch7",
                    "ch8",
                ]
            )
            self._f.flush()

        # IMPORTANT: use enum mode
        self.myo = Myo(mode=emg_mode.RAW)

    def connect(self):
        self.myo.add_emg_handler(self._on_emg)
        self.myo.connect()

        # Prevent "stuck" runs: make serial reads time out instead of blocking forever
        # This is the key fix for your symptom.
        try:
            self.myo.bt.ser.timeout = self.serial_timeout_s
        except Exception as e:
            print("Warning: could not set serial timeout:", e, flush=True)

        # keep awake + optional feedback
        try:
            self.myo.sleep_mode(1)
            self.myo.set_leds([0, 128, 0], [0, 128, 0])
            self.myo.vibrate(1)
        except Exception:
            pass

    def close(self):
        try:
            self._f.flush()
        finally:
            self._f.close()

    def start_segment(self, label: str):
        if label not in self.labels:
            raise ValueError(f"Unknown label '{label}'. Valid: {self.labels}")
        self.segment_id += 1
        self.current_label = label
        self.sample_index = 0

    def set_recording(self, enabled: bool):
        self._recording_enabled = bool(enabled)

    def _on_emg(self, emg, moving=0):
        # In your Myo implementation, RAW samples are already 8 signed int8 (tuple of len 8)
        if emg is None or len(emg) != 8:
            self.bad_frames += 1
            return

        if not self._recording_enabled:
            # During rest, we still pump the event loop but we discard samples
            return

        now = time.time()
        row = [
            now,
            self.session_id,
            self.segment_id,
            self.sample_index,
            self.current_label,
            *emg,
        ]
        self._w.writerow(row)

        self.sample_index += 1
        self.frames_written += 1

        if (self.frames_written % self.flush_every) == 0:
            self._f.flush()

    def _pump_once(self):
        """
        Pump one packet. With serial timeout set, this won't block forever.
        """
        self.myo.run()
        # tiny sleep reduces CPU spin
        time.sleep(0.001)

    def run_phase_with_countdown(self, seconds: float, title: str):
        """
        Runs a timed phase (rest or recording), pumping Myo continuously,
        and printing a countdown once per second.
        """
        seconds = float(seconds)
        if seconds <= 0:
            return

        print(title, flush=True)
        end = time.time() + seconds
        next_print = int(seconds)  # remaining seconds to print next

        while True:
            now = time.time()
            remaining = end - now
            if remaining <= 0:
                break

            # print once per second
            r_int = int(remaining)
            if r_int < next_print:
                next_print = r_int
                # +1 so it displays "2...1..." rather than skipping quickly
                print(f"  {r_int + 1}...", flush=True)

            self._pump_once()


def record_static_holds_raw_with_countdown(
    output_csv: str,
    seconds_per_class: float = 8.0,
    rest_seconds: float = 2.0,
    session_id: Optional[str] = None,
    labels: List[str] = LABELS,
):
    rec = RawMyoCsvRecorder(output_csv=output_csv, session_id=session_id, labels=labels)

    print("Connecting Myo (RAW 200Hz, unfiltered)...", flush=True)
    rec.connect()

    try:
        print(f"Session: {rec.session_id}", flush=True)
        print(
            f"Will record {len(labels)} classes x {seconds_per_class:.1f}s", flush=True
        )

        for lab in labels:
            print("\n" + "=" * 60, flush=True)
            print(f"HOLD: {lab.upper()}", flush=True)
            print("=" * 60, flush=True)

            # REST PHASE: pump but DO NOT record
            rec.set_recording(False)
            if rest_seconds > 0:
                rec.run_phase_with_countdown(rest_seconds, title="Get ready:")

            # RECORD PHASE: pump AND record
            rec.start_segment(lab)
            rec.set_recording(True)
            rec.run_phase_with_countdown(seconds_per_class, title="Recording:")

            rec.set_recording(False)
            print(
                f"Segment done. frames_written={rec.frames_written}, bad_frames={rec.bad_frames}",
                flush=True,
            )

        print("\nDone.", flush=True)
        print(f"Saved: {output_csv}", flush=True)
        print(f"session_id: {rec.session_id}", flush=True)
        print(f"frames_written: {rec.frames_written}", flush=True)
        print(f"bad_frames: {rec.bad_frames}", flush=True)

    finally:
        rec.close()
