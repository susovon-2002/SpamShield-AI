"""Per-user Windows DPAPI protection for local credentials."""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class CREDENTIALW(ctypes.Structure):
    _fields_ = [("Flags", wintypes.DWORD), ("Type", wintypes.DWORD), ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR), ("LastWritten", FILETIME), ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)), ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR)]


def _cred_api():
    if os.name != "nt":
        raise OSError("Windows Credential Manager is only available on Windows")
    advapi = ctypes.WinDLL("Advapi32", use_last_error=True)
    advapi.CredWriteW.argtypes = [ctypes.POINTER(CREDENTIALW), wintypes.DWORD]
    advapi.CredWriteW.restype = wintypes.BOOL
    advapi.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(CREDENTIALW))]
    advapi.CredReadW.restype = wintypes.BOOL
    advapi.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    advapi.CredDeleteW.restype = wintypes.BOOL
    advapi.CredFree.argtypes = [ctypes.c_void_p]
    advapi.CredFree.restype = None
    return advapi


def credential_target(address: str) -> str:
    return "SpamShieldAI/IMAP/" + address.strip().lower()


def store_credential(address: str, secret: str) -> str:
    """Store a secret in the current Windows user's Credential Manager."""
    api = _cred_api()
    target = credential_target(address)
    blob = secret.encode("utf-8")
    if len(blob) > 2560:
        raise ValueError("Credential exceeds the Windows Credential Manager size limit")
    buf = ctypes.create_string_buffer(blob)
    cred = CREDENTIALW(0, 1, target, "SpamShield AI IMAP credential", FILETIME(), len(blob),
                       ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)), 2, 0, None, None, address)
    if not api.CredWriteW(ctypes.byref(cred), 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return "wincred:" + target


def read_credential(reference: str) -> str:
    if not reference.startswith("wincred:"):
        raise ValueError("Unknown credential reference")
    api = _cred_api()
    pointer = ctypes.POINTER(CREDENTIALW)()
    if not api.CredReadW(reference[8:], 1, 0, ctypes.byref(pointer)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        cred = pointer.contents
        return ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize).decode("utf-8")
    finally:
        api.CredFree(pointer)


def delete_credential(reference: str) -> None:
    if not reference.startswith("wincred:"):
        return
    api = _cred_api()
    if not api.CredDeleteW(reference[8:], 1, 0):
        error = ctypes.get_last_error()
        # ERROR_NOT_FOUND is harmless for idempotent account removal.
        if error != 1168:
            raise ctypes.WinError(error)


class DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


def _crypt(data: bytes, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise OSError("Windows DPAPI is only available on Windows")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    crypt32.CryptProtectData.argtypes = [ctypes.POINTER(DATA_BLOB), wintypes.LPCWSTR, ctypes.POINTER(DATA_BLOB),
                                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    crypt32.CryptUnprotectData.argtypes = [ctypes.POINTER(DATA_BLOB), ctypes.POINTER(wintypes.LPWSTR),
                                           ctypes.POINTER(DATA_BLOB), ctypes.c_void_p, ctypes.c_void_p,
                                           wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    source_buf = ctypes.create_string_buffer(data)
    source = DATA_BLOB(len(data), ctypes.cast(source_buf, ctypes.POINTER(ctypes.c_byte)))
    target = DATA_BLOB()
    if decrypt:
        ok = crypt32.CryptUnprotectData(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target))
    else:
        ok = crypt32.CryptProtectData(ctypes.byref(source), "SpamShield", None, None, None, 1, ctypes.byref(target))
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(target.pbData, target.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(target.pbData, ctypes.c_void_p))


def protect(text: str) -> bytes:
    return _crypt(text.encode("utf-8"), decrypt=False)


def unprotect(blob: bytes) -> str:
    return _crypt(blob, decrypt=True).decode("utf-8")
