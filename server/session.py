"""Per-vehicle state. In memory for the PoC (Redis later)."""
import time
from dataclasses import dataclass, field


@dataclass
class Session:
    vehicle_id: str
    driver_lang: str = "ar"
    passenger_lang: str | None = None
    last_seen: float = field(default_factory=time.time)

    def new_passenger(self) -> None:
        self.passenger_lang = None


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def hello(self, vehicle_id: str, driver_lang: str) -> Session:
        """Get or create. The passenger language survives a reconnect."""
        session = self._sessions.setdefault(vehicle_id, Session(vehicle_id))
        session.driver_lang = driver_lang
        session.last_seen = time.time()
        return session
