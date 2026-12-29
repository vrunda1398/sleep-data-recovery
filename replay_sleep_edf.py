"""Replay the complete 30-second epochs in one Sleep-EDF recording."""

import argparse
from collections import Counter
from pathlib import Path

from replay import EPOCH_SECONDS, NightReplay


def edf_start_stamp(path: Path) -> bytes:
    with path.open("rb") as edf:
        edf.seek(168)
        stamp = edf.read(16)
    if len(stamp) != 16 or not stamp.strip():
        raise ValueError(f"Missing EDF start date and time in {path.name}.")
    return stamp


def load_epochs(psg: Path, hypnogram: Path) -> list[str]:
    import mne

    if edf_start_stamp(psg) != edf_start_stamp(hypnogram):
        raise ValueError("The PSG and hypnogram must have the same start time.")

    with mne.io.read_raw_edf(psg, preload=False, verbose="ERROR") as recording:
        sampling_rate = recording.info["sfreq"]
        samples_per_epoch = round(EPOCH_SECONDS * sampling_rate)
        expected_epochs = recording.n_times // samples_per_epoch
        if expected_epochs < 2:
            raise ValueError("The recording must contain at least two complete epochs.")

        annotations = mne.read_annotations(hypnogram)
        labels = ["Unscored"] * expected_epochs
        assigned = set()
        for annotation in annotations:
            start = annotation["onset"]
            end = start + annotation["duration"]
            if not annotation["description"].startswith(("Sleep stage ", "Movement time")):
                continue
            first_epoch = round(start / EPOCH_SECONDS)
            end_epoch = round(end / EPOCH_SECONDS)
            if (
                abs(start - first_epoch * EPOCH_SECONDS) > 1 / sampling_rate
                or abs(end - end_epoch * EPOCH_SECONDS) > 1 / sampling_rate
            ):
                raise ValueError("A stage annotation does not align with the epoch grid.")
            for epoch in range(max(0, first_epoch), min(expected_epochs, end_epoch)):
                if epoch in assigned:
                    raise ValueError("Stage annotations overlap within the recording.")
                labels[epoch] = annotation["description"]
                assigned.add(epoch)
        if not assigned:
            raise ValueError("No stage annotations overlap the recording.")
        return labels


def replay_epochs(labels: list[str]) -> None:
    expected = len(labels)
    if expected < 2:
        raise ValueError("Replay requires at least two epochs.")
    split = expected // 2
    replay = NightReplay(expected)
    staged_counts = Counter()
    for start, end in ((0, split), (split, expected)):
        report = replay.ingest(start, end - start)
        staged_counts.update(labels[start:end])
        status = "Complete" if report.complete else "Incomplete"
        print(f"{status} | {report.received_epochs}/{expected} epochs | {dict(staged_counts)}")
        if report.complete != (end == expected):
            raise RuntimeError("Unexpected replay coverage.")
    one_shot = NightReplay(expected).ingest(0, expected)
    if report != one_shot or staged_counts != Counter(labels):
        raise RuntimeError("The final report does not match one-shot ingestion.")
    print("Final coverage and stage counts match one-shot ingestion.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("psg", type=Path, help="Path to the PSG EDF file")
    parser.add_argument("hypnogram", type=Path, help="Path to the matching hypnogram EDF file")
    args = parser.parse_args()
    replay_epochs(load_epochs(args.psg, args.hypnogram))


if __name__ == "__main__":
    main()
