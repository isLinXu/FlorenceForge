"""Client for a separately running official GroundAnything service."""


class GroundAnythingClient:
    """Run referring-box queries using the official service protocol."""

    def __init__(self, base_url="http://127.0.0.1:8101/v1", model="groundinganything", *, timeout=120):
        try:
            from grounding_anything import GroundingAnything
        except ImportError as exc:
            raise RuntimeError("Install the official grounding_anything client to use this service") from exc
        self._client = GroundingAnything(base_url=base_url, model=model, timeout=timeout)

    def predict(self, image, phrase, *, max_tokens=4096):
        """Return the official result, including parse failures and raw output."""
        return self._client.predict(image, phrase, task="bbox", max_tokens=max_tokens)
