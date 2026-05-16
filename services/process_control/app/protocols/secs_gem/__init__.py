"""SECS/GEM codec — the protocol every fab tool speaks.

SECS-II (SEMI E5) defines a binary, typed message format used by
every modern fab tool: lithography steppers, etch chambers, CVD
reactors, ion implanters, metrology equipment. HSMS (SEMI E37) is
its TCP/IP transport layer.

Without SECS/GEM, the platform is "benchtop instruments + after-the-
fact STDF." With it, the platform becomes the place real fab tools
report state, send alarms, and stream measurement traces.

This module is the codec layer — pure protocol, no networking yet.
The shape mirrors the STDF codec: parser-first, well-tested as a
library, with transport / state-machine / GEM-state layers landing
on top in follow-up PRs.

Public API
----------
- `SecsItem` ABC + concrete types (`SecsItemList`, `SecsItemAscii`,
  `SecsItemU4`, ...) for every SECS-II data type the platform
  encounters.
- Convenience builders `u1/u2/u4/u8`, `i1/i2/i4/i8`, `f4/f8`,
  `ascii_/binary/boolean`, `list_` for ergonomic message construction.
- `SecsMessage` — stream + function + Wbit + session/system bytes + body.
- `encode_message` / `decode_message` — HSMS-framed wire bytes.
- HSMS session-type constants (`HSMS_DATA`, `HSMS_SELECT_REQ`, ...).
- `SecsDecodeError` — typed exception for malformed bytes.
"""

from .items import (
    FMT_ASCII,
    FMT_BINARY,
    FMT_BOOLEAN,
    FMT_F4,
    FMT_F8,
    FMT_I1,
    FMT_I2,
    FMT_I4,
    FMT_I8,
    FMT_LIST,
    FMT_U1,
    FMT_U2,
    FMT_U4,
    FMT_U8,
    SecsDecodeError,
    SecsItem,
    SecsItemAscii,
    SecsItemBinary,
    SecsItemBoolean,
    SecsItemF4,
    SecsItemF8,
    SecsItemI1,
    SecsItemI2,
    SecsItemI4,
    SecsItemI8,
    SecsItemList,
    SecsItemRaw,
    SecsItemU1,
    SecsItemU2,
    SecsItemU4,
    SecsItemU8,
    ascii_,
    binary,
    boolean,
    decode_item,
    f4,
    f8,
    i1,
    i2,
    i4,
    i8,
    list_,
    pack_item_header,
    u1,
    u2,
    u4,
    u8,
)
from .messages import (
    HSMS_DATA,
    HSMS_DESELECT_REQ,
    HSMS_DESELECT_RSP,
    HSMS_LINKTEST_REQ,
    HSMS_LINKTEST_RSP,
    HSMS_REJECT_REQ,
    HSMS_SELECT_REQ,
    HSMS_SELECT_RSP,
    HSMS_SEPARATE_REQ,
    PTYPE_SECS_II,
    SecsMessage,
    decode_message,
    encode_message,
    is_primary,
    is_reply,
    sxfy,
)
from .state import (
    HsmsConnectionError,
    HsmsRejectError,
    HsmsState,
    HsmsTimeoutError,
    HsmsTimers,
)
from .transport import HsmsConnection, HsmsServer

__all__ = [
    "FMT_ASCII",
    "FMT_BINARY",
    "FMT_BOOLEAN",
    "FMT_F4",
    "FMT_F8",
    "FMT_I1",
    "FMT_I2",
    "FMT_I4",
    "FMT_I8",
    "FMT_LIST",
    "FMT_U1",
    "FMT_U2",
    "FMT_U4",
    "FMT_U8",
    "HSMS_DATA",
    "HSMS_DESELECT_REQ",
    "HSMS_DESELECT_RSP",
    "HSMS_LINKTEST_REQ",
    "HSMS_LINKTEST_RSP",
    "HSMS_REJECT_REQ",
    "HSMS_SELECT_REQ",
    "HSMS_SELECT_RSP",
    "HSMS_SEPARATE_REQ",
    "HsmsConnection",
    "HsmsConnectionError",
    "HsmsRejectError",
    "HsmsServer",
    "HsmsState",
    "HsmsTimeoutError",
    "HsmsTimers",
    "PTYPE_SECS_II",
    "SecsDecodeError",
    "SecsItem",
    "SecsItemAscii",
    "SecsItemBinary",
    "SecsItemBoolean",
    "SecsItemF4",
    "SecsItemF8",
    "SecsItemI1",
    "SecsItemI2",
    "SecsItemI4",
    "SecsItemI8",
    "SecsItemList",
    "SecsItemRaw",
    "SecsItemU1",
    "SecsItemU2",
    "SecsItemU4",
    "SecsItemU8",
    "SecsMessage",
    "ascii_",
    "binary",
    "boolean",
    "decode_item",
    "decode_message",
    "encode_message",
    "f4",
    "f8",
    "i1",
    "i2",
    "i4",
    "i8",
    "is_primary",
    "is_reply",
    "list_",
    "pack_item_header",
    "sxfy",
    "u1",
    "u2",
    "u4",
    "u8",
]
