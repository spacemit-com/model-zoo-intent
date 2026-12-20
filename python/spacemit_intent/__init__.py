# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Python interface for the model-zoo-intent Laya and Kev backends."""

import json

from ._spacemit_intent import IntentCapabilities, IntentConfig, NativeEngine

__all__ = [
    "IntentCapabilities",
    "IntentConfig",
    "IntentEngine",
]


class IntentEngine:
    """Reuse one native session; concurrent calls on this instance are serialized."""

    def __init__(self, config=None):
        self._engine = NativeEngine(config if config is not None else IntentConfig.preset("laya"))

    def call(self, request):
        """Accept an ordered dict or a JSON string and return a result dict."""
        if isinstance(request, dict):
            request = json.dumps(request, ensure_ascii=False, allow_nan=False)
        elif not isinstance(request, str):
            raise TypeError("request must be a dict or JSON string")
        return json.loads(self.call_json(request))

    def call_json(self, request_json):
        """Accept a JSON string and return JSON, preserving option insertion order."""
        return self._engine.call_json(request_json)

    def get_config(self):
        return self._engine.get_config()

    def get_runtime_version(self):
        return self._engine.get_runtime_version()

    def get_capabilities(self):
        return self._engine.get_capabilities()
