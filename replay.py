from dataclasses import dataclass

EPOCH_SECONDS = 30


@dataclass(frozen=True)
class CoverageReport:
    received_epochs: int
    expected_epochs: int

    @property
    def complete(self) -> bool:
        return self.received_epochs == self.expected_epochs


class NightReplay:
    def __init__(self, expected_epochs: int) -> None:
        if expected_epochs <= 0:
            raise ValueError("Expected epoch count must be positive.")

        self.expected_epochs = expected_epochs
        self._received: set[int] = set()

    def ingest(self, start_epoch: int, epoch_count: int) -> CoverageReport:
        end_epoch = start_epoch + epoch_count

        if start_epoch < 0 or epoch_count <= 0 or end_epoch > self.expected_epochs:
            raise ValueError("Chunk must be a nonempty range within the recording.")

        self._received.update(range(start_epoch, end_epoch))
        return CoverageReport(len(self._received), self.expected_epochs)


def main() -> None:
    expected = 480
    first_chunk = 240
    replay = NightReplay(expected)

    provisional = replay.ingest(0, first_chunk)
    final = replay.ingest(first_chunk, expected - first_chunk)

    one_shot = NightReplay(expected).ingest(0, expected)

    for report in (provisional, final):
        status = "Complete" if report.complete else "Incomplete"
        minutes = report.received_epochs * EPOCH_SECONDS / 60
        print(
            f"{status} | {report.received_epochs}/{report.expected_epochs} epochs "
            f"| {minutes:g} minutes received"
        )

    if provisional.complete or not final.complete or final != one_shot:
        raise RuntimeError("Replay failed the completeness or one-shot check.")

    print("Final coverage report matches one-shot ingestion.")


if __name__ == "__main__":
    main()