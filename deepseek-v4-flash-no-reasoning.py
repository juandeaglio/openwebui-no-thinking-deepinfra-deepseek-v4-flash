"""
DeepSeek V4 Flash — No Reasoning Mode (via DeepInfra)
=======================================================
Open WebUI Pipe that injects {"thinking": {"type": "disabled"}} to
disable reasoning/thinking on DeepSeek V4 Flash when served through
DeepInfra's OpenAI-compatible API.

Key detail: When sending raw HTTP (not the OpenAI Python SDK), the
"thinking" parameter must be at the TOP LEVEL of the JSON body, NOT
inside an "extra_body" wrapper. "extra_body" is an SDK-only concept
that the client library flattens before sending.

Features:
  - Uses DeepInfra as the provider (api.deepinfra.com/v1/openai)
  - Model name: deepseek-ai/DeepSeek-V4-Flash
  - Injects {"thinking": {"type": "disabled"}} at top level
  - Supports streaming and non-streaming responses
  - Configurable model filter and prefix

Installation:
  1. Go to Workspace -> Functions -> "+"
  2. Paste this script, set a title like "DeepSeek V4 Flash No-Reasoning"
  3. Save and enable
  4. Set your DeepInfra API key in the Valves panel
  5. Select "DEEPINFRA/deepseek-ai/DeepSeek-V4-Flash" from the model list

WARNING: Pipe functions run arbitrary Python on your server.
         Only install from trusted sources. Review code before importing.
"""

from pydantic import BaseModel, Field
import httpx


class Pipe:
    class Valves(BaseModel):
        DEEPINFRA_API_BASE_URL: str = Field(
            default="https://api.deepinfra.com/v1/openai",
            description="Base URL for DeepInfra OpenAI-compatible API endpoints.",
        )
        DEEPINFRA_API_KEY: str = Field(
            default="",
            description="DeepInfra API key (Bearer token).",
        )
        MODEL_FILTER: str = Field(
            default="DeepSeek-V4-Flash",
            description="Only show models whose ID contains this string (case-insensitive). "
            "Set to empty string to show all available models.",
        )
        NAME_PREFIX: str = Field(
            default="DEEPINFRA/",
            description="Prefix displayed before model names in the model selector.",
        )

    def __init__(self):
        self.valves = self.Valves()

    async def pipes(self):
        """Fetch and return available DeepInfra models for the model selector."""
        if not self.valves.DEEPINFRA_API_KEY:
            return [
                {
                    "id": "error",
                    "name": "API Key not provided - set it in Valves.",
                }
            ]

        headers = {
            "Authorization": f"Bearer {self.valves.DEEPINFRA_API_KEY}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient() as client:
                r = await client.get(
                    f"{self.valves.DEEPINFRA_API_BASE_URL}/models",
                    headers=headers,
                )
                r.raise_for_status()
                models = r.json()
        except httpx.HTTPStatusError as e:
            return [
                {
                    "id": "error",
                    "name": f"API error {e.response.status_code}. Check your API key.",
                }
            ]
        except httpx.RequestError as e:
            return [
                {
                    "id": "error",
                    "name": f"Connection error: {e}. Check BASE_URL.",
                }
            ]

        filter_text = self.valves.MODEL_FILTER.lower().strip()
        result = []
        for model in models.get("data", []):
            model_id: str = model.get("id", "")
            model_name: str = model.get("name", model_id)

            if filter_text and filter_text not in model_id.lower():
                continue

            result.append(
                {
                    "id": model_id,
                    "name": f'{self.valves.NAME_PREFIX}{model_name}',
                }
            )

        if not result:
            return [
                {
                    "id": "error",
                    "name": f'No models matching "{filter_text}" found on DeepInfra.',
                }
            ]

        return result

    async def pipe(self, body: dict, __user__: dict):
        """Forward the request to DeepInfra with thinking disabled."""
        if not self.valves.DEEPINFRA_API_KEY:
            return "Error: DeepInfra API Key is not configured."

        headers = {
            "Authorization": f"Bearer {self.valves.DEEPINFRA_API_KEY}",
            "Content-Type": "application/json",
        }

        # Extract the real model ID from the prefixed name.
        raw_model: str = body.get("model", "")
        if "." in raw_model:
            model_id = raw_model[raw_model.find(".") + 1 :]
        else:
            model_id = raw_model

        # -------------------------------------------------------
        # KEY LOGIC: inject thinking-disabled into the payload
        # -------------------------------------------------------
        # When sending raw HTTP over the wire (not using the OpenAI
        # Python SDK), "extra_body" is NOT a recognized field.
        # The OpenAI SDK's extra_body gets merged into the top-level
        # JSON before sending. So we put "thinking" at the top level
        # directly.
        #
        # DeepInfra DeepSeek V4 Flash accepts:
        #   {"thinking": {"type": "disabled"}}
        # alongside the standard chat completions fields.
        # -------------------------------------------------------

        # Start from the original body but strip out any "extra_body"
        # that Open WebUI might have set (it'd be meaningless here).
        payload = {k: v for k, v in body.items() if k != "extra_body"}

        # Override model and inject thinking param at top level.
        payload["model"] = model_id
        payload["thinking"] = {"type": "disabled"}

        url = f"{self.valves.DEEPINFRA_API_BASE_URL}/chat/completions"

        try:
            if body.get("stream", False):
                # Return the async generator directly (not wrapped in
                # another coroutine) so Open WebUI can iterate it.
                return self._stream(url, payload, headers)
            else:
                return await self._non_stream(url, payload, headers)
        except Exception as e:
            return f"Error: {e}"

    async def _non_stream(self, url: str, payload: dict, headers: dict):
        """Handle non-streaming (single JSON) response."""
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(url, json=payload, headers=headers)
            r.raise_for_status()
            return r.json()

    def _stream(self, url: str, payload: dict, headers: dict):
        """
        Handle streaming (SSE) response as an async generator.

        This is a SYNC function that returns an async generator.
        The Pipe's pipe() method returns this directly so Open WebUI
        can iterate it as a stream without an extra await wrapper.
        """
        async def event_stream():
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", url, json=payload, headers=headers
                ) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        # Yield ALL lines including empty ones.
                        # SSE uses blank lines as event delimiters.
                        yield line

        return event_stream()
