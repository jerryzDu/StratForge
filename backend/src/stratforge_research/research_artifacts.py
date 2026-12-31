"""Version-one local research documents and verified daily snapshots."""

from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .backtesting import market_data_fingerprint
from .data import validate_daily_ohlcv
from .models import DailyMarketData, MarketDataMetadata, PriceAdjustment


def document(payload: dict) -> str:
    """Canonical UTF-8 JSON for the local Python ledger. Reject nonfinite numbers."""
    return json.dumps({"version": 1, "payload": payload}, allow_nan=False,
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def unpack(text: str) -> dict:
    record = json.loads(text)
    if record["version"] != 1:
        raise ValueError("Unsupported research document version")
    return record["payload"]


def digest(content: bytes) -> str:
    return sha256(content).hexdigest()


def publish(directory: Path, content: bytes) -> str:
    key = digest(content)
    path = directory / key
    if not path.exists():
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    read_verified(directory, key)
    return key


def read_verified(directory: Path, key: str) -> bytes:
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid artifact identifier")
    content = (directory / key).read_bytes()
    if digest(content) != key:
        raise ValueError("Artifact digest mismatch")
    return content


def snapshot(data: DailyMarketData) -> bytes:
    data = validate_daily_ohlcv(data.frame, data.metadata)
    metadata = asdict(data.metadata)
    metadata["retrieved_at"] = data.metadata.retrieved_at.isoformat()
    return document({
        "metadata": metadata,
        "columns": list(data.frame.columns),
        "index_unit": data.frame.index.unit,
        "rows": [[stamp.isoformat(), *values] for stamp, *values in
                 data.frame.itertuples(index=True, name=None)],
        "fingerprint": market_data_fingerprint(data),
    }).encode()


def restore(content: bytes) -> DailyMarketData:
    payload = unpack(content.decode())
    metadata = payload["metadata"]
    metadata["retrieved_at"] = datetime.fromisoformat(metadata["retrieved_at"])
    metadata["price_adjustment"] = PriceAdjustment(metadata["price_adjustment"])
    rows = payload["rows"]
    frame = pd.DataFrame(
        [row[1:] for row in rows], columns=payload["columns"],
        index=pd.DatetimeIndex([row[0] for row in rows], name="bar_end").as_unit(payload["index_unit"]),
    )
    data = validate_daily_ohlcv(frame, MarketDataMetadata(**metadata))
    if market_data_fingerprint(data) != payload["fingerprint"]:
        raise ValueError("Snapshot does not reproduce original market data")
    return data
