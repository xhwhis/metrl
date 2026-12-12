//! Decoder for the `pgoutput` logical replication protocol, version 1, with
//! binary column values.

use bytes::{Buf, Bytes};
use error_stack::{Report, ResultExt};

use crate::MetaError;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Relation {
    pub(crate) id: u32,
    pub(crate) table: String,
    pub(crate) columns: Vec<Column>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Column {
    pub(crate) name: String,
    /// Resolved only when the column is read, so a column of a type Metrl
    /// does not know fails nothing until something reads it.
    pub(crate) type_oid: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Value {
    Null,
    /// An out-of-line (TOAST) value the change did not modify, so it was not
    /// sent.
    Unchanged,
    Binary(Bytes),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Message {
    Relation(Relation),
    Insert {
        relation: u32,
        row: Vec<Value>,
    },
    Update {
        relation: u32,
        /// The old key, sent only when the update changed it or the table has
        /// `REPLICA IDENTITY FULL`.
        old_key: Option<Vec<Value>>,
        row: Vec<Value>,
    },
    Delete {
        relation: u32,
        key: Vec<Value>,
    },
    Truncate {
        relations: Vec<u32>,
    },
    /// Messages Metrl does not act on: types, origins, and logical messages.
    Ignored,
}

pub(crate) fn decode(mut data: Bytes) -> Result<Message, Report<MetaError>> {
    let tag = data.try_get_u8().change_context(MetaError::CDC)?;
    let message = match tag {
        b'R' => {
            let id = data.try_get_u32().change_context(MetaError::CDC)?;
            let _namespace = string(&mut data)?;
            let table = string(&mut data)?;
            let _replica_identity = data.try_get_u8().change_context(MetaError::CDC)?;
            let count = usize::try_from(data.try_get_i16().change_context(MetaError::CDC)?)
                .change_context(MetaError::CDC)
                .attach("negative relation column count")?;
            let columns = (0..count)
                .map(|_| {
                    let _flags = data.try_get_u8().change_context(MetaError::CDC)?;
                    let name = string(&mut data)?;
                    let type_oid = data.try_get_u32().change_context(MetaError::CDC)?;
                    let _modifier = data.try_get_i32().change_context(MetaError::CDC)?;
                    Ok(Column { name, type_oid })
                })
                .collect::<Result<_, Report<MetaError>>>()?;
            Message::Relation(Relation { id, table, columns })
        }
        b'I' => {
            let relation = data.try_get_u32().change_context(MetaError::CDC)?;
            if data.try_get_u8().change_context(MetaError::CDC)? != b'N' {
                return Err(Report::new(MetaError::CDC).attach("insert without a new tuple"));
            }
            Message::Insert {
                relation,
                row: tuple(&mut data)?,
            }
        }
        b'U' => {
            let relation = data.try_get_u32().change_context(MetaError::CDC)?;
            let mut marker = data.try_get_u8().change_context(MetaError::CDC)?;
            let old_key = match marker {
                b'K' | b'O' => {
                    let key = tuple(&mut data)?;
                    marker = data.try_get_u8().change_context(MetaError::CDC)?;
                    Some(key)
                }
                _ => None,
            };
            if marker != b'N' {
                return Err(Report::new(MetaError::CDC).attach("update without a new tuple"));
            }
            Message::Update {
                relation,
                old_key,
                row: tuple(&mut data)?,
            }
        }
        b'D' => {
            let relation = data.try_get_u32().change_context(MetaError::CDC)?;
            let marker = data.try_get_u8().change_context(MetaError::CDC)?;
            if marker != b'K' && marker != b'O' {
                return Err(Report::new(MetaError::CDC).attach("delete without a key tuple"));
            }
            Message::Delete {
                relation,
                key: tuple(&mut data)?,
            }
        }
        b'T' => {
            let count = data.try_get_u32().change_context(MetaError::CDC)?;
            let _options = data.try_get_u8().change_context(MetaError::CDC)?;
            let relations = (0..count)
                .map(|_| data.try_get_u32().change_context(MetaError::CDC))
                .collect::<Result<_, _>>()?;
            Message::Truncate { relations }
        }
        _ => Message::Ignored,
    };
    Ok(message)
}

fn string(data: &mut Bytes) -> Result<String, Report<MetaError>> {
    let end = data
        .iter()
        .position(|&byte| byte == 0)
        .ok_or_else(|| Report::new(MetaError::CDC).attach("unterminated string"))?;
    let value = data.split_to(end);
    data.advance(1);
    String::from_utf8(value.to_vec()).change_context(MetaError::CDC)
}

fn tuple(data: &mut Bytes) -> Result<Vec<Value>, Report<MetaError>> {
    let count = usize::try_from(data.try_get_i16().change_context(MetaError::CDC)?)
        .change_context(MetaError::CDC)
        .attach("negative tuple column count")?;
    (0..count)
        .map(|_| {
            let kind = data.try_get_u8().change_context(MetaError::CDC)?;
            match kind {
                b'n' => Ok(Value::Null),
                b'u' => Ok(Value::Unchanged),
                b'b' => {
                    let length =
                        usize::try_from(data.try_get_i32().change_context(MetaError::CDC)?)
                            .change_context(MetaError::CDC)
                            .attach("negative binary column length")?;
                    if data.remaining() < length {
                        return Err(Report::new(MetaError::CDC).attach("truncated column value"));
                    }
                    Ok(Value::Binary(data.split_to(length)))
                }
                _ => {
                    Err(Report::new(MetaError::CDC)
                        .attach(format!("unknown column kind {:?}", char::from(kind))))
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::{Column, Message, Relation, Value, decode};

    // Catches wire-format parsing bugs across pgoutput v1 Relation, Insert,
    // Truncate, and ignored protocol tags, including empty/multi-byte binary,
    // NULL, and TOAST-unchanged columns.
    #[test]
    fn decodes_relation_insert_truncate_and_ignored_frames() {
        // Relation: oid=0x0000_4001, namespace="public", table="workers",
        // replica_identity='d', 2 columns: ("id", oid=2950) and ("bases",
        // oid=3802).
        let relation = Bytes::from_static(&[
            b'R', 0x00, 0x00, 0x40, 0x01, // oid
            b'p', b'u', b'b', b'l', b'i', b'c', 0, // namespace
            b'w', b'o', b'r', b'k', b'e', b'r', b's', 0,    // table
            b'd', // replica identity
            0x00, 0x02, // 2 columns
            1, b'i', b'd', 0, 0x00, 0x00, 0x0b, 0x86, 0xff, 0xff, 0xff, 0xff, // id (2950)
            0, b'b', b'a', b's', b'e', b's', 0, 0x00, 0x00, 0x0e, 0xda, 0xff, 0xff, 0xff,
            0xff, // bases (3802)
        ]);
        assert_eq!(
            decode(relation).expect("relation frame decodes"),
            Message::Relation(Relation {
                id: 0x4001,
                table: "workers".to_owned(),
                columns: vec![
                    Column {
                        name: "id".to_owned(),
                        type_oid: 2950,
                    },
                    Column {
                        name: "bases".to_owned(),
                        type_oid: 3802,
                    },
                ],
            }),
            "relation OID, table name, and columns must match wire bytes"
        );

        let insert = Bytes::from_static(&[
            b'I', 0x00, 0x00, 0x40, 0x01, b'N', 0x00, 0x04, // 4 columns
            b'b', 0x00, 0x00, 0x00, 0x00, // empty binary
            b'b', 0x00, 0x00, 0x00, 0x03, 0xde, 0xad, 0xbe, // 3-byte binary
            b'n', // null
            b'u', // unchanged TOAST
        ]);
        assert_eq!(
            decode(insert).expect("insert frame decodes"),
            Message::Insert {
                relation: 0x4001,
                row: vec![
                    Value::Binary(Bytes::new()),
                    Value::Binary(Bytes::from_static(&[0xde, 0xad, 0xbe])),
                    Value::Null,
                    Value::Unchanged,
                ],
            },
            "insert tuple must preserve empty binary, bytes, null, and TOAST unchanged"
        );

        let truncate = Bytes::from_static(&[
            b'T', 0x00, 0x00, 0x00, 0x02, // 2 relations
            0x01, // options
            0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x20,
        ]);
        assert_eq!(
            decode(truncate).expect("truncate decodes"),
            Message::Truncate {
                relations: vec![0x10, 0x20],
            },
            "truncate must decode every listed relation OID"
        );

        for tag in *b"BCYOM" {
            assert_eq!(
                decode(Bytes::from(vec![tag, 0, 1, 2])).expect("ignored tag decodes"),
                Message::Ignored,
                "protocol tag {:?} must decode as Ignored",
                char::from(tag)
            );
        }
    }

    // Catches Update K/O/N framing, Delete K/O framing, and TOAST-unchanged
    // columns on Update rows.
    #[test]
    fn decodes_update_and_delete_markers_with_toast_columns() {
        let update_plain = Bytes::from_static(&[
            b'U', 0x00, 0x00, 0x40, 0x01, b'N', 0x00, 0x02, b'u', b'b', 0x00, 0x00, 0x00, 0x01,
            0x7f,
        ]);
        assert_eq!(
            decode(update_plain).expect("plain update decodes"),
            Message::Update {
                relation: 0x4001,
                old_key: None,
                row: vec![Value::Unchanged, Value::Binary(Bytes::from_static(&[0x7f]))],
            },
            "plain update must decode with no old_key and preserve TOAST unchanged"
        );

        for marker in *b"KO" {
            let update_with_old = Bytes::from(vec![
                b'U', 0x00, 0x00, 0x00, 0x07, marker, 0x00, 0x01, b'b', 0x00, 0x00, 0x00, 0x02,
                0x01, 0x02, b'N', 0x00, 0x01, b'b', 0x00, 0x00, 0x00, 0x02, 0x03, 0x04,
            ]);
            assert_eq!(
                decode(update_with_old).expect("update with old tuple decodes"),
                Message::Update {
                    relation: 7,
                    old_key: Some(vec![Value::Binary(Bytes::from_static(&[0x01, 0x02]))]),
                    row: vec![Value::Binary(Bytes::from_static(&[0x03, 0x04]))],
                },
                "update with marker {:?} must decode old_key and new row",
                char::from(marker)
            );

            let delete = Bytes::from(vec![
                b'D', 0x00, 0x00, 0x00, 0x09, marker, 0x00, 0x02, b'b', 0x00, 0x00, 0x00, 0x01,
                0xaa, b'n',
            ]);
            assert_eq!(
                decode(delete).expect("delete decodes"),
                Message::Delete {
                    relation: 9,
                    key: vec![Value::Binary(Bytes::from_static(&[0xaa])), Value::Null],
                },
                "delete with marker {:?} must decode key tuple",
                char::from(marker)
            );
        }
    }

    // Catches truncated frames, negative counts/lengths, non-binary text
    // columns, invalid UTF-8 names, and misplaced tuple markers silently
    // succeeding instead of failing CDC so it resyncs.
    #[test]
    fn rejects_truncated_and_malformed_pgoutput_frames() {
        let cases: &[(&str, &[u8])] = &[
            ("empty frame", &[]),
            ("relation unterminated namespace", &[b'R', 0, 0, 0, 1, b'p']),
            (
                "relation invalid utf8 table",
                &[b'R', 0, 0, 0, 1, 0, 0xff, 0, b'd', 0, 0],
            ),
            (
                "relation negative column count",
                &[b'R', 0, 0, 0, 1, 0, b't', 0, b'd', 0xff, 0xff],
            ),
            (
                "relation truncated column header",
                &[b'R', 0, 0, 0, 1, 0, b't', 0, b'd', 0, 1, 0, b'c', 0, 0],
            ),
            ("insert missing N marker", &[b'I', 0, 0, 0, 1, b'K', 0, 0]),
            (
                "insert negative tuple count",
                &[b'I', 0, 0, 0, 1, b'N', 0xff, 0xff],
            ),
            (
                "insert text-format column instead of binary",
                &[b'I', 0, 0, 0, 1, b'N', 0, 1, b't', 0, 0, 0, 1, b'1'],
            ),
            (
                "insert negative binary length",
                &[b'I', 0, 0, 0, 1, b'N', 0, 1, b'b', 0xff, 0xff, 0xff, 0xff],
            ),
            (
                "insert binary length past end of frame",
                &[b'I', 0, 0, 0, 1, b'N', 0, 1, b'b', 0, 0, 0, 4, 1, 2],
            ),
            ("update wrong first marker", &[b'U', 0, 0, 0, 1, b'X']),
            (
                "update K not followed by N",
                &[b'U', 0, 0, 0, 1, b'K', 0, 0, b'X'],
            ),
            ("delete wrong marker", &[b'D', 0, 0, 0, 1, b'N', 0, 0]),
            (
                "truncate missing second relation oid",
                &[b'T', 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0],
            ),
        ];
        for &(name, raw) in cases {
            assert!(
                decode(Bytes::copy_from_slice(raw)).is_err(),
                "malformed frame {name:?} must fail decoding"
            );
        }
    }
}
