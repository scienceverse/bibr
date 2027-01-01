from dataclasses import dataclass
from pathlib import Path

from bibr.input.supported_files import raw_file_extension_of


@dataclass
class InputFormat:
    file_extension: str
    detected_mime_type: str
    file_type: str


@dataclass
class InputFile:
    path: str | Path
    # First 16 hex characters of ``sha256`` (cache keys, internal identity).
    file_hash: str | None = None
    file_name: str | None = None
    input_format: InputFormat | None = None
    is_supported: bool = False
    is_valid: bool = False
    is_corrupted: bool = False
    is_encrypted: bool = False
    native_artifact: object | None = None
    # Full SHA-256 hex digest of the input bytes, exported as ``source.sha256``.
    sha256: str | None = None

    def __post_init__(self):
        self.path = Path(self.path)
        self.file_name = self.path.name
        self.file_extension = raw_file_extension_of(self.path)
