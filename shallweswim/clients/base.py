"""Base class for API clients.

Architecture
------------
All API clients inherit from BaseApiClient and use `request_with_retry` to wrap
their concrete request helper. The helper is usually named `_execute_request`,
but it is intentionally not part of the base class contract because each
external service needs a different request signature.

Implementation Pattern for _execute_request
-------------------------------------------
Subclasses MUST structure `_execute_request` with TWO SEPARATE PHASES:

1. **FETCH PHASE** (inside try/except):
   - Perform the actual API call or library function
   - Catch ONLY network/connection errors here
   - Raise RetryableClientError for transient errors (timeouts, connection refused,
     protocol/decode failures, retryable HTTP statuses)
   - Raise client-specific *ApiError for unexpected fetch failures

2. **VALIDATION PHASE** (OUTSIDE try/except):
   - Check if the response indicates "no data" (expected condition)
   - Raise StationUnavailableError for confirmed "no data" conditions
   - Raise client-specific *DataError for unexpected formats

Example structure:
    async def _execute_request(self, ..., location_code: str) -> pd.DataFrame:
        # --- FETCH PHASE ---
        try:
            raw_result = await self._do_api_call(...)
        except NetworkErrors as e:
            raise RetryableClientError(...) from e
        except Exception as e:
            raise MyClientApiError(...) from e

        # --- VALIDATION PHASE (outside try!) ---
        if raw_result is empty:
            self.log(..., level=WARNING)
            raise StationUnavailableError(...)  # Propagates naturally
        if raw_result has unexpected format:
            self.log(..., level=ERROR)
            raise MyClientDataError(...)

        return raw_result

WHY THIS PATTERN MATTERS:
- StationUnavailableError raised in validation phase propagates naturally
- If validation were inside the try block, `except Exception` would catch it
- This caused bugs where expected "no data" was logged as ERROR instead of WARNING
- See ARCHITECTURE.md Section 5 for full error handling documentation

Error Hierarchy
---------------
- BaseClientError: Base for all client errors
  - RetryableClientError: Transient errors, will be retried
  - StationUnavailableError: Expected "no data" condition (WARNING, not ERROR)
  - *ApiError (per client): Unexpected errors during fetch
  - *DataError (per client): Unexpected response format
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

import aiohttp
import tenacity

from shallweswim import events


class BaseClientError(Exception):
    """Base exception for all client-related errors.

    Attributes:
        status: HTTP status the provider answered with, when the error came
            from a response status, and None otherwise. Callers that treat one
            status differently from another read it here rather than parsing
            the message; the deep-history walk waits out a CO-OPS 403 this way.
    """

    def __init__(self, *args: object, status: int | None = None) -> None:
        """Build a client error, optionally recording the HTTP status."""
        super().__init__(*args)
        self.status = status


class ClientConnectionError(BaseClientError):
    """Indicates a connection error after exhausting retries."""


class RetryableClientError(BaseClientError):
    """Exception raised when a client encounters a transient, retryable error."""


class StationUnavailableError(BaseClientError):
    """Station is temporarily unavailable or has no data.

    This is an EXPECTED operational condition, not a bug.
    Use ONLY when we're confident the station is offline or has no data,
    NOT for unexpected data formats or parsing failures.

    Examples:
    - NDBC text files are unavailable or empty for the requested range
    - COOPS returns "No data was found" message
    - Empty DataFrame with zero rows for requested time range
    """


RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def is_retryable_http_status(status_code: int) -> bool:
    """Return whether an HTTP status usually represents a transient failure."""
    return status_code in RETRYABLE_HTTP_STATUSES


def request_timeout(timeout_seconds: float) -> aiohttp.ClientTimeout:
    """Return the standard aiohttp timeout object for one upstream request."""
    return aiohttp.ClientTimeout(total=timeout_seconds)


def retryable_timeout_error(
    *, timeout_seconds: float, provider: str, resource: str
) -> RetryableClientError:
    """Build a retryable timeout error with consistent wording."""
    return RetryableClientError(
        f"Request timed out after {timeout_seconds}s for {provider} {resource}"
    )


def retryable_network_error(
    *, provider: str, action: str, error: BaseException
) -> RetryableClientError:
    """Build a retryable network/protocol error with consistent details."""
    return RetryableClientError(
        f"Network error during {provider} request {action}: "
        f"{error.__class__.__name__}: {error}"
    )


def raise_if_retryable_http_status(status_code: int, message: str) -> None:
    """Raise RetryableClientError when an HTTP status should be retried."""
    if is_retryable_http_status(status_code):
        raise RetryableClientError(message, status=status_code)


ResponseT = TypeVar("ResponseT")

_provider_request_semaphores: dict[str, asyncio.Semaphore] = {}
_provider_request_loops: dict[str, asyncio.AbstractEventLoop] = {}


def get_provider_request_semaphore(
    provider: str, max_concurrent_requests: int
) -> asyncio.Semaphore:
    """Return the process-local request semaphore for an upstream provider.

    Semaphores are bound to the current event loop, so tests and app restarts
    that create a new loop must get a fresh semaphore.
    """
    if max_concurrent_requests < 1:
        raise ValueError("max_concurrent_requests must be at least 1")

    loop = asyncio.get_running_loop()
    existing_loop = _provider_request_loops.get(provider)
    semaphore = _provider_request_semaphores.get(provider)
    if semaphore is None or existing_loop is not loop:
        semaphore = asyncio.Semaphore(max_concurrent_requests)
        _provider_request_semaphores[provider] = semaphore
        _provider_request_loops[provider] = loop
    return semaphore


@contextlib.asynccontextmanager
async def provider_request_slot(
    provider: str, max_concurrent_requests: int
) -> AsyncIterator[None]:
    """Limit active HTTP requests to one upstream provider in this process."""
    semaphore = get_provider_request_semaphore(provider, max_concurrent_requests)
    async with semaphore:
        yield


class BaseApiClient:
    """Base class for API clients with built-in retry logic."""

    # Tenacity configuration
    MAX_RETRIES: int = 4  # Total attempts = MAX_RETRIES + 1
    INITIAL_RETRY_DELAY: float = 0.5  # seconds
    MAX_RETRY_DELAY: float = 5.0  # seconds
    REQUEST_TIMEOUT: float = 30.0  # seconds - timeout for individual API requests

    def __init__(self, session: aiohttp.ClientSession):
        self._session = session
        self.logger = logging.getLogger(self.__class__.__name__)

    @property
    def client_type(self) -> str:
        """Return a string identifier for the client type (e.g., 'coops', 'nwis')."""
        return self.__class__.__name__.lower()

    def log(
        self,
        message: str,
        level: int = logging.INFO,
        location_code: str | None = None,
        *,
        extra: dict[str, object] | None = None,
    ) -> None:
        """Log a message with standardized formatting including client type and location.

        A record at ERROR or above whose `extra` names no `component` gets
        `failure_fields`, merged under any fields given, so every ERROR a
        client logs is tagged as a feed's failure without each call site
        remembering to. Most are about a provider's answer. Some are not: the
        `except Exception` blocks that wrap processing after a successful
        fetch (in the NDBC, NWIS, and CO-OPS clients) also catch defects in
        our own parsing code. Those are tagged too, so such a defect is
        reported as the feed's failure and pages through the repeated feed
        failures policy, not the application error policy.
        tests/test_log_event_contract.py holds every ERROR in the clients to
        this method.

        Args:
            message: The message to log
            level: The logging level (default: INFO)
            location_code: The location the request was made for
            extra: Approved structured fields to attach to the log record
        """
        prefix = f"[{location_code or 'general'}][{self.client_type}]"
        formatted_message = f"{prefix} {message}"
        if level >= logging.ERROR and (extra is None or "component" not in extra):
            extra = {**self.failure_fields(location_code), **(extra or {})}
        logging.log(level, formatted_message, extra=extra)

    @staticmethod
    def failure_fields(location_code: str | None) -> dict[str, object]:
        """Structured fields for an ERROR a provider's answer caused.

        Every ERROR a client logs carries them (see `log`): they mark it as
        a feed's failure, which the repeated feed failures policy reports, so
        the application error policy excludes it (infra/MONITORING.md). No
        `operation` is set, so no metric counts the line; the feed's own
        `feed_update` event does.

        Args:
            location_code: The location the request was made for; with none,
                the `location` field is omitted rather than logged as null.

        Returns:
            The fields to pass as the log call's `extra`.
        """
        fields: dict[str, object] = {
            "component": events.COMPONENT_CLIENT,
            "outcome": events.OUTCOME_FAILED,
        }
        if location_code is not None:
            fields["location"] = location_code
        return fields

    def _log_retry(self, retry_state: tenacity.RetryCallState) -> None:
        """Log retry attempts using tenacity's state and the instance's log method."""
        # Extract location_code from the arguments passed to the wrapped function.
        location_code = retry_state.kwargs.get("location_code", "unknown")
        attempt_num = retry_state.attempt_number
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        wait_time = (
            getattr(retry_state.next_action, "sleep", None)
            if retry_state.next_action
            else None
        )
        self.log(
            (
                f"Retryable error encountered (Attempt {attempt_num}/{self.MAX_RETRIES + 1}): "
                f"{exception.__class__.__name__ if exception else 'Unknown'}: {exception if exception else 'Unknown error'}. Retrying in {wait_time:.2f}s..."
                if wait_time
                else "Retrying..."
            ),
            level=logging.WARNING,
            location_code=location_code,
        )

    async def request_with_retry(
        self,
        location_code: str,
        execute_request: Callable[..., Awaitable[ResponseT]],
        *args: Any,
        **kwargs: Any,
    ) -> ResponseT:
        """Executes the client-specific request with retry logic using tenacity.

        Args:
            location_code: The location code for logging.
            execute_request: Client-specific async request helper to call.
            *args: Positional arguments to pass to execute_request.
            **kwargs: Keyword arguments to pass to execute_request.

        Returns:
            The result of execute_request on success.

        Raises:
            RetryableClientError: If the request fails after all retries due to transient issues.
            Exception: Any non-retryable exception raised by execute_request.
        """

        # Define the retry strategy using tenacity
        retry_decorator = tenacity.retry(
            stop=tenacity.stop_after_attempt(self.MAX_RETRIES + 1),
            wait=tenacity.wait_random_exponential(
                multiplier=self.INITIAL_RETRY_DELAY, max=self.MAX_RETRY_DELAY
            ),
            retry=tenacity.retry_if_exception_type(RetryableClientError),
            before_sleep=self._log_retry,
            reraise=True,  # Re-raise the last exception if all retries fail
        )

        # Apply the decorator dynamically to the concrete request helper.
        # We need to wrap it in an inner async function to apply the decorator correctly
        # Pass location_code explicitly for the logger
        async def decorated_execute(*inner_args: Any, **inner_kwargs: Any) -> ResponseT:
            return await execute_request(*inner_args, **inner_kwargs)

        # Add location_code to kwargs if not already present, for the logger
        if "location_code" not in kwargs:
            kwargs["location_code"] = location_code

        try:
            # Call the decorated execution function
            result: ResponseT = await retry_decorator(decorated_execute)(
                *args, **kwargs
            )
            return result
        except RetryableClientError as e:
            # Log final failure after all retries. `log` tags it as a
            # provider's exhausted request, which monitoring routes to the
            # per-feed failure policy rather than the application error one.
            self.log(
                f"API request failed after {self.MAX_RETRIES + 1} attempts due to retryable errors: "
                f"{e.__class__.__name__}: {e}",
                level=logging.ERROR,
                location_code=location_code,
            )
            raise  # Re-raise the final RetryableClientError
        except StationUnavailableError:
            # Expected operational condition - already logged as WARNING by the request helper.
            raise
        except Exception as e:
            # Log non-retryable failures immediately
            self.log(
                f"API request failed due to a non-retryable error: {e.__class__.__name__}: {e}",
                level=logging.ERROR,
                location_code=location_code,
            )
            raise  # Re-raise other exceptions

    # TODO: Define common methods and properties here, e.g.,
    # - Common utility functions (e.g., date formatting) -> COULD BE ADDED LATER
