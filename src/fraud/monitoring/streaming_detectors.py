"""River ADWIN and Page-Hinkley streaming detectors."""

from __future__ import annotations

from river.drift import ADWIN, PageHinkley


class StreamingDetectors:
    """Maintain named River detectors for feature and error streams."""

    def __init__(
        self,
        adwin_delta: float = 0.002,
        page_delta: float = 0.005,
        page_threshold: float = 50.0,
    ) -> None:
        self.adwin_delta = adwin_delta
        self.page_delta = page_delta
        self.page_threshold = page_threshold
        self.adwin: dict[str, ADWIN] = {}
        self.page_hinkley: dict[str, PageHinkley] = {}

    def update_adwin(self, name: str, value: float) -> bool:
        """Update or create a named ADWIN detector."""

        detector = self.adwin.setdefault(name, ADWIN(delta=self.adwin_delta))
        detector.update(value)
        return bool(detector.drift_detected)

    def update_page_hinkley(self, name: str, value: float) -> bool:
        """Update or create a named Page-Hinkley detector."""

        detector = self.page_hinkley.setdefault(
            name,
            PageHinkley(delta=self.page_delta, threshold=self.page_threshold),
        )
        detector.update(value)
        return bool(detector.drift_detected)
