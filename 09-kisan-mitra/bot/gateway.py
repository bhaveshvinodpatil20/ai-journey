"""The bot's side of the gateway in `api/`."""

import httpx


class GatewayError(Exception):
    def __init__(self, code: str, retry_after: int = 0):
        super().__init__(code)
        self.code, self.retry_after = code, retry_after


class Gateway:
    def __init__(self, url: str, key: str, timeout: float = 120.0):
        self.http = httpx.AsyncClient(base_url=url, headers={"X-API-Key": key}, timeout=timeout)

    async def _call(self, method: str, path: str, user: int, **options) -> dict:
        try:
            response = await self.http.request(
                method, path, headers={"X-User": str(user)}, **options
            )
            body = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise GatewayError("unavailable") from error
        if response.status_code != 200:
            wait = response.headers.get("Retry-After", "0")
            raise GatewayError(
                str(body.get("error", "unavailable")), int(wait) if wait.isdigit() else 0
            )
        return body

    async def ask(self, user: int, kind: str, data: str | bytes) -> dict:
        if kind == "text":
            return await self._call("POST", "/ask", user, data={"text": data})
        return await self._call("POST", "/ask", user, files={kind: (kind, data)})

    async def feedback(self, user: int, request_id: str, helpful: bool) -> None:
        body = {"request_id": request_id, "helpful": helpful}
        await self._call("POST", "/feedback", user, json=body)

    async def forget(self, user: int) -> int:
        return (await self._call("DELETE", "/me", user))["deleted"]

    async def close(self) -> None:
        await self.http.aclose()
