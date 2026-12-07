//! The versioned container every model file this crate writes carries, and the checked reader
//! for it. Layout: the 4-byte magic `BSM1`, a `u32` version (currently 1), a `u64` holding the
//! file's total length, then the model's own body — little-endian, depth-first, in exactly the
//! field order each model's `to_bytes` writes. Every read goes through [`Reader`], so a
//! truncated, damaged or foreign byte string comes back as a [`ModelFileError`] instead of a
//! panic (the webfold Rust standard's PAN-1: no panic on external input).

use std::fmt;

/// The magic every file written by [`crate::GbmModel::to_bytes`] and
/// [`crate::MulticlassGbmModel::to_bytes`] starts with: the ASCII bytes `BSM1`.
pub(crate) const MAGIC: [u8; 4] = *b"BSM1";

/// The container version this crate writes, and the only one [`open`] accepts.
pub(crate) const VERSION: u32 = 1;

/// Header size: magic (4) + version (4) + total length (8).
const HEADER_LEN: usize = 16;

/// Everything that can be wrong with a byte string handed to
/// [`crate::GbmModel::from_bytes`] or [`crate::MulticlassGbmModel::from_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelFileError {
    /// The first four bytes were not `BSM1`.
    WrongMagic {
        /// The four bytes that were there instead.
        found: [u8; 4],
    },
    /// The version field named a format this reader does not know.
    UnsupportedVersion {
        /// The version the file carries.
        found: u32,
    },
    /// A field needed more bytes than the file had left.
    Truncated {
        /// Bytes the field needed.
        needed: usize,
        /// Bytes the file had left.
        have: usize,
    },
    /// The model parsed whole but bytes remained after its last field.
    TrailingBytes {
        /// How many bytes remained.
        count: usize,
    },
    /// A one-byte tag held a value outside its tag set (node tag, loss tag, or the strict
    /// `missing_goes_left` byte).
    InvalidTag {
        /// Byte offset the tag sits at.
        offset: usize,
        /// The value found there.
        value: u8,
    },
    /// A field carried a value the format cannot represent.
    InvalidShape {
        /// Byte offset the field starts at.
        offset: usize,
        /// What was wrong with it.
        reason: &'static str,
    },
}

impl fmt::Display for ModelFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongMagic { found } => {
                write!(
                    f,
                    "model file: wrong magic: expected \"BSM1\", found {found:?}"
                )
            }
            Self::UnsupportedVersion { found } => {
                write!(
                    f,
                    "model file: unsupported version {found} (this reader reads version 1)"
                )
            }
            Self::Truncated { needed, have } => {
                write!(
                    f,
                    "model file: truncated: needed {needed} byte(s), had {have}"
                )
            }
            Self::TrailingBytes { count } => {
                write!(f, "model file: {count} trailing byte(s) after the model")
            }
            Self::InvalidTag { offset, value } => {
                write!(f, "model file: invalid tag byte {value} at offset {offset}")
            }
            Self::InvalidShape { offset, reason } => {
                write!(f, "model file: invalid field at offset {offset}: {reason}")
            }
        }
    }
}

impl std::error::Error for ModelFileError {}

/// A checked cursor over a model file's bytes. Every read verifies the remaining length and
/// returns a [`ModelFileError`] on shortfall — no indexing past the end, no unwrap — and
/// [`Reader::finish`] rejects whatever is left after the model parsed whole.
pub(crate) struct Reader<'a> {
    /// The whole file.
    bytes: &'a [u8],
    /// Offset of the next unread byte; never past `bytes.len()`.
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Offset of the next unread byte — the `offset` the tag and shape errors carry.
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// The next `n` bytes, or [`ModelFileError::Truncated`] when fewer remain.
    fn take(&mut self, n: usize) -> Result<&'a [u8], ModelFileError> {
        let have = self.bytes.len() - self.pos;
        if have < n {
            return Err(ModelFileError::Truncated { needed: n, have });
        }
        let bytes = self.bytes;
        let out = &bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    /// One byte.
    pub(crate) fn u8(&mut self) -> Result<u8, ModelFileError> {
        Ok(self.take(1)?[0])
    }

    /// Four little-endian bytes.
    pub(crate) fn u32(&mut self) -> Result<u32, ModelFileError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Eight little-endian bytes.
    pub(crate) fn u64(&mut self) -> Result<u64, ModelFileError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Eight little-endian bytes read as an IEEE-754 double (bit-exact, payload included).
    pub(crate) fn f64(&mut self) -> Result<f64, ModelFileError> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Reject anything left after a whole model parsed: a file may not carry bytes past its
    /// last field.
    pub(crate) fn finish(&self) -> Result<(), ModelFileError> {
        let left = self.bytes.len() - self.pos;
        if left == 0 {
            Ok(())
        } else {
            Err(ModelFileError::TrailingBytes { count: left })
        }
    }
}

/// Write the container header: magic, version, and a zero placeholder for the total length
/// that [`patch_length`] fills once the body is in.
pub(crate) fn write_header(out: &mut Vec<u8>) {
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
}

/// Overwrite the header's length placeholder with the buffer's real total length. The slice
/// `out[8..HEADER_LEN]` is exactly the placeholder [`write_header`] wrote, so the indexing
/// cannot go out of bounds; `usize as u64` is a widening cast on every supported target.
pub(crate) fn patch_length(out: &mut [u8]) {
    let total = out.len();
    out[8..HEADER_LEN].copy_from_slice(&(total as u64).to_le_bytes());
}

/// Check a file's container header and return a [`Reader`] positioned at the body. The magic
/// must be `BSM1`, the version must be [`VERSION`], and the declared total length must equal
/// the buffer's length — the caller handed `bytes` in full, so any other declared length is a
/// corrupted header ([`ModelFileError::InvalidShape`] at offset 8, the length field).
pub(crate) fn open(bytes: &[u8]) -> Result<Reader<'_>, ModelFileError> {
    let mut r = Reader::new(bytes);
    let mut magic = [0u8; 4];
    magic.copy_from_slice(r.take(4)?);
    if magic != MAGIC {
        return Err(ModelFileError::WrongMagic { found: magic });
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(ModelFileError::UnsupportedVersion { found: version });
    }
    let total = r.u64()?;
    if total != bytes.len() as u64 {
        return Err(ModelFileError::InvalidShape {
            offset: 8,
            reason: "length field does not equal the buffer length",
        });
    }
    Ok(r)
}
