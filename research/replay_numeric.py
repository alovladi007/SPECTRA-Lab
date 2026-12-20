"""Strict field and numeric comparisons for exported Studio measurements."""

import math


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def numeric(v):
    return type(v) in (float, int) and math.isfinite(v)


def compare(label, actual, expected):
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), label + " fields")
        for k, value in expected.items():
            compare(f"{label}.{k}", actual[k], value)
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), label + " length")
        for i, value in enumerate(expected):
            compare(f"{label}[{i}]", actual[i], value)
    elif isinstance(expected, float):
        check(numeric(actual) and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8), label)
    else:
        check(type(actual) is type(expected) and actual == expected, label)
