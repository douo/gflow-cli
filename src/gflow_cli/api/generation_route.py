"""Domain generation route predicates and measured allowlists.

This pure domain module determines whether an image, video, or upscale request can
safely be submitted directly over HTTP without driving the Flow user interface, and
plans the required browser visibility before any browser context is launched.
"""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple, cast

from gflow_cli.api.image import (
    MAX_IMAGE_REFERENCES,
    GenerateImageRequest,
    reference_cap_for,
)
from gflow_cli.api.image import (
    Aspect as ImageAspect,
)
from gflow_cli.api.image import (
    Model as ImageModel,
)
from gflow_cli.api.submit_policy import BrowserVisibility, VisibilitySetting
from gflow_cli.api.video import (
    I2V_DEFAULT_MODEL,
    EditVideoRequest,
    GenerateVideoRequest,
    Mode,
    VideoModel,
)
from gflow_cli.api.video import (
    Aspect as VideoAspect,
)
from gflow_cli.api.video_extend import ExtendVideoRequest
from gflow_cli.config import UiMode

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

__all__ = [
    "catalog_workflow_id",
    "IMAGE_WIRE_MODELS",
    "DIRECT_UPSCALE_SCALES",
    "MEASURED_VIDEO_KEYS",
    "VIDEO_FAMILY_MODELS",
    "VIDEO_RESOLUTION_ENUMS",
    "Route",
    "VideoWireTarget",
    "choose_image_route",
    "choose_image_upscale_route",
    "choose_upscale_route",
    "direct_upscale_allowed",
    "choose_video_route",
    "direct_can_serve",
    "multi_ref_limit",
    "is_bare_t2v",
    "plan_visibility",
    "selected_video_request",
    "upscale_aspect_slot",
    "video_target",
]


class Route(StrEnum):
    """Destination transport route for a generation or upscale request."""

    DIRECT = "direct"
    UI = "ui"


class VideoWireTarget(NamedTuple):
    """Wire model identifier and aspect ratio slot index for direct video POST."""

    wire_key: str
    aspect_slot: int


#: Image models with measured wire bodies on flow.google.com.
IMAGE_WIRE_MODELS: dict[ImageModel, str] = {
    ImageModel.NARWHAL: "BELUGA",
    ImageModel.HARBOR_SEAL: "HARBOR_SEAL",
    ImageModel.GEM_PIX_2: "GEM_PIX_2",
    ImageModel.BELUGA_THINKING_MED: "BELUGA_THINKING_MED",
}
#: Image aspects with measured ``ogiZ0b`` wire codes on flow.google.com (#1967).
MEASURED_DIRECT_ASPECTS: frozenset[ImageAspect] = frozenset(
    {
        ImageAspect.PORTRAIT,
        ImageAspect.LANDSCAPE,
        ImageAspect.SQUARE,
        ImageAspect.LANDSCAPE_FOUR_THREE,
        ImageAspect.PORTRAIT_THREE_FOUR,
    }
)

#: Exact (model, mode, duration, resolution, aspect) tuples measured on flow.google.com.
#:
#: * Omni 1.2 Flash T2V 4s 360p (16:9 / 9:16): captured & replayed direct (spike 2026-11-27).
#: * Veo 3.1 Lite I2V (9:16 / 16:9, default or explicit 8s): ``veo_3_1_i2v_lite`` carries
#:   ``videoLengthSeconds=8`` and both ``PORTRAIT`` (slot 1) and ``LANDSCAPE`` (slot 2) in
#:   Flow's catalog; captured & replayed direct on ``eb1hJf`` (spike 2026-11-27).
#: * Omni 1.2 Flash I2V (3–15s, 360p / 720p, 16:9 / 9:16): ``macaron_cookie_i2v_<N>s[_360p]``
#:   keys are catalogued in ``HTrJv`` (no resolution suffix at 720p), and ``eb1hJf`` with
#:   ``macaron_cookie_i2v_4s_360p`` at slot 2 was accepted live over direct HTTP (spike 2026-11-27).
MEASURED_VIDEO_KEYS: dict[
    tuple[VideoModel | None, Mode, int | None, str | None, VideoAspect],
    VideoWireTarget,
] = {
    (VideoModel.OMNI_1_2_FLASH, Mode.T2V, 4, "360p", VideoAspect.LANDSCAPE): VideoWireTarget(
        "macaron_cookie_t2v_4s_360p", 2
    ),
    (VideoModel.OMNI_1_2_FLASH, Mode.T2V, 4, "360p", VideoAspect.PORTRAIT): VideoWireTarget(
        "macaron_cookie_t2v_4s_360p", 1
    ),
    (VideoModel.VEO_3_1_LITE, Mode.I2V, None, None, VideoAspect.PORTRAIT): VideoWireTarget(
        "veo_3_1_i2v_lite", 1
    ),
    (VideoModel.VEO_3_1_LITE, Mode.I2V, 8, None, VideoAspect.PORTRAIT): VideoWireTarget(
        "veo_3_1_i2v_lite", 1
    ),
    (VideoModel.VEO_3_1_LITE, Mode.I2V, None, None, VideoAspect.LANDSCAPE): VideoWireTarget(
        "veo_3_1_i2v_lite", 2
    ),
    (VideoModel.VEO_3_1_LITE, Mode.I2V, 8, None, VideoAspect.LANDSCAPE): VideoWireTarget(
        "veo_3_1_i2v_lite", 2
    ),
    **{
        (VideoModel.OMNI_1_2_FLASH, Mode.I2V, seconds, resolution, aspect): VideoWireTarget(
            f"macaron_cookie_i2v_{seconds}s{suffix}", aspect_slot
        )
        for seconds in range(3, 16)
        for resolution, suffix in (("720p", ""), ("360p", "_360p"))
        for aspect, aspect_slot in ((VideoAspect.PORTRAIT, 1), (VideoAspect.LANDSCAPE, 2))
    },
}

#: The composer's ``videoModelFamilyId`` (``localStorage['flow-prompt-box-settings']``, spike
#: 2026-11-27-selected-video-model) per model. A family not listed keys nothing: the UI path.
VIDEO_FAMILY_MODELS: dict[str, VideoModel] = {"macaron_cookie": VideoModel.OMNI_1_2_FLASH}
#: The composer's ``videoResolution`` enum, as measured (4 is 360p); any other value is unmapped.
VIDEO_RESOLUTION_ENUMS: dict[int, str] = {4: "360p"}

#: Video upscale scales sent over direct HTTP on flow.google.com, any model or duration.
#: 1080p, 720p and 270p were measured (spike 2026-12-07); 4K (billed, Ultra only) goes direct
#: by decision, unmeasured, unless a credit cap needs the menu's quote.
DIRECT_UPSCALE_SCALES = frozenset({"4k", "1080p", "720p", "270p"})
#: Image upscale scales sent over direct HTTP (``SPrCad``) on flow.google.com. 2K was
#: measured (spike 2026-12-08); 4K and 8K (Ultra only; 8K is offered for Nano Banana 3 images)
#: were each measured once on 2026-12-09 on a contributor's Ultra account, at 0 credits.
DIRECT_IMAGE_UPSCALE_SCALES = frozenset({"2k", "4k", "8k"})
#: Most image references one direct ``ogiZ0b`` carries (per-model cap still applies via
#: ``reference_cap_for``: 14 for nano3, 10 for nano2/nano-pro, 3 for nano2-lite).
DIRECT_MAX_IMAGE_REFS = MAX_IMAGE_REFERENCES
#: The ``p0UkFb`` item's aspect slot per catalogued aspect, both spellings; square is unmeasured.
#: The CLI name a user types for each image model, for messages.
_MODEL_NAMES = {
    ImageModel.HARBOR_SEAL: "nano2-lite",
    ImageModel.GEM_PIX_2: "nano-pro",
    ImageModel.BELUGA_THINKING_MED: "nano3",
    ImageModel.IMAGEN_3_5: "image4",
}
UPSCALE_ASPECT_SLOTS = {"16:9": 2, "landscape": 2, "9:16": 1, "portrait": 1}


def direct_can_serve(request: GenerateImageRequest) -> bool:
    """True for an image request whose wire model, aspect and reference shape can be
    sent over direct HTTP ``ogiZ0b``.

    Supports all wire-mapped image models (``nano2``, ``nano3``, ``nano-pro``,
    ``nano2-lite``), the 5 classic aspects (9:16, 16:9, 1:1, 4:3, 3:4; the 9
    dropdown-only ratios route via UI, #1967), count 1-4, and up to each model's
    reference cap (e.g. 14 for ``nano3``, 10 for ``nano2``) of distinct references
    (in-project or cross-project), or one named character (count 1-4).
    """
    return (
        request.model in IMAGE_WIRE_MODELS
        and request.aspect in MEASURED_DIRECT_ASPECTS
        and _model_shape_measured(request)
        and _references_measured(request)
        and _characters_measured(request)
        and not request.ref_paths
        and not request.instructions
        and request.thinking_level is None
        # The pane's resolution radio rode the wire as Z9cAtf entry[17] on a UI run (#1985);
        # whether a direct body accepts it is NOT MEASURED, so an explicit one goes via the UI.
        and request.resolution is None
        and "@" not in request.prompt
        and request.ui_mode is not UiMode.AGENTIC
    )


def _model_shape_measured(request: GenerateImageRequest) -> bool:
    return request.model in IMAGE_WIRE_MODELS


def multi_ref_limit(request: GenerateImageRequest) -> str | None:
    """The direct-route limit several image references break, or ``None``: 2 up to
    ``reference_cap_for(request.model)`` distinct references on any wire-mapped model."""
    refs = request.refs
    if len(refs) < 2:  # noqa: PLR2004 - one reference has its own rules
        return None
    if request.model not in IMAGE_WIRE_MODELS:
        name = _MODEL_NAMES.get(request.model, request.model.value)
        return f"several image references with {name}"
    cap = min(DIRECT_MAX_IMAGE_REFS, reference_cap_for(request.model))
    if len(refs) > cap:
        return f"more than {cap} image references"
    if len({ref.name.lower() for ref in refs}) != len(refs):
        return "the same image reference twice"
    return None


def _references_measured(request: GenerateImageRequest) -> bool:
    return multi_ref_limit(request) is None


def _characters_measured(request: GenerateImageRequest) -> bool:
    ids, names = request.reference_entities, request.reference_entity_names
    if not ids and not names:
        return True
    return len(ids) <= 1 and len(names) == 1 and bool(names[0]) and not request.refs


def choose_image_route(
    request: GenerateImageRequest,
    *,
    flow_host: str,
    proxy_configured: bool,
) -> Route:
    """Decide whether an image generation request can be served directly over HTTP."""
    if not direct_can_serve(request):
        return Route.UI
    if not _is_environment_supported(flow_host=flow_host, proxy_configured=proxy_configured):
        return Route.UI
    return Route.DIRECT


def _is_environment_supported(*, flow_host: str, proxy_configured: bool) -> bool:
    return flow_host != "labs.google" and not proxy_configured


def _has_credit_cap(effective_max_credits: int | None, request_cap: int | None) -> bool:
    return effective_max_credits is not None or request_cap is not None


def _has_video_references(request: GenerateVideoRequest) -> bool:
    return bool(
        request.reference_images
        or request.ref_names
        or request.reference_entities
        or request.reference_entity_names
        or request.reference_audio is not None
    )


def _has_end_frame(request: GenerateVideoRequest) -> bool:
    return bool(
        request.end_image
        or request.end_image_ref_name
        or request.end_image_ref_id
        or request.end_image_ref_display_name
    )


def _resolve_video_model(request: GenerateVideoRequest) -> VideoModel | None:
    if request.mode == Mode.I2V:
        # A local start frame only: an in-project one carries no bytes for the crop box.
        if request.start_image is None or _has_end_frame(request):
            return None
        return request.model if request.model is not None else I2V_DEFAULT_MODEL
    if request.mode == Mode.T2V:
        return request.model
    return None


def _plain_video_clip(request: GenerateVideoRequest) -> bool:
    return (
        1 <= request.count <= 4
        and not _has_video_references(request)
        and request.ui_mode is not UiMode.AGENTIC
    )


def video_target(request: GenerateVideoRequest) -> VideoWireTarget | None:
    """The measured wire key and aspect slot for ``request``'s shape, or ``None`` (the UI path).

    Shape only: count 1–4, no references, not the agentic UI, an i2v start frame that is a
    local file, and an exact measured tuple. The host, the proxy and the credit cap are the
    caller's (:func:`choose_video_route`).
    """
    if not _plain_video_clip(request):
        return None
    model = _resolve_video_model(request)
    if model is None:
        return None
    return MEASURED_VIDEO_KEYS.get(
        (model, request.mode, request.duration, request.resolution, request.aspect)
    )


def is_bare_t2v(request: GenerateVideoRequest) -> bool:
    """A plain t2v (count 1–4) with no model: key comes from account selection after launch."""
    return request.mode is Mode.T2V and request.model is None and _plain_video_clip(request)


def _int_field(selection: Mapping[str, object], name: str) -> int | None:
    value = selection.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def selected_video_request(
    request: GenerateVideoRequest, selection: Mapping[str, object]
) -> GenerateVideoRequest | None:
    """``request`` with the model, duration and resolution the account's selection names.

    ``selection`` is the composer's saved picker state (``flow-prompt-box-settings``). A
    duration or resolution the request sets explicitly wins, as it does in Flow's UI. An
    unmapped family or resolution enum, or a combination the request rejects (a duration the
    model does not allow), resolves to ``None``; whether the result is measured is
    :func:`video_target`'s decision, the single lookup.
    """
    family = selection.get("videoModelFamilyId")
    model = VIDEO_FAMILY_MODELS.get(family) if isinstance(family, str) else None
    resolution_enum = _int_field(selection, "videoResolution")
    resolution = request.resolution or (
        None if resolution_enum is None else VIDEO_RESOLUTION_ENUMS.get(resolution_enum)
    )
    if model is None or resolution is None:
        return None
    duration = request.duration
    if duration is None:
        duration = _int_field(selection, "videoDuration")
    try:
        selected: GenerateVideoRequest = replace(
            request, model=model, duration=duration, resolution=resolution
        )
    except ValueError:
        return None
    return selected


def choose_video_route(
    request: GenerateVideoRequest | ExtendVideoRequest | EditVideoRequest,
    *,
    flow_host: str,
    proxy_configured: bool,
    effective_max_credits: int | None,
) -> Route:
    """Decide whether a video generation request can be served directly over HTTP.

    The caller must resolve any environment or profile credit caps before calling.
    An unresolvable credit cap must be passed as an explicit cap (route UI), never as "no cap".
    """
    if not _is_environment_supported(flow_host=flow_host, proxy_configured=proxy_configured):
        return Route.UI
    if isinstance(request, (ExtendVideoRequest, EditVideoRequest)):
        return Route.UI
    if _has_credit_cap(effective_max_credits, request.max_credits):
        return Route.UI
    # A mention can resolve to a reference after launch, which the direct frame cannot carry.
    if "@" in request.prompt:
        return Route.UI
    # A bare t2v plans direct (headless) unless an explicit duration or resolution rules out
    # every measured key: the transport reads the selection on the armed page and ends NotSent
    # when it is unread or unmeasured, so an unmeasured selection costs at most one extra
    # (headed) launch for the UI path.
    if is_bare_t2v(request):
        return Route.DIRECT if _bare_t2v_can_key(request) else Route.UI
    return Route.DIRECT if video_target(request) is not None else Route.UI


def _bare_t2v_can_key(request: GenerateVideoRequest) -> bool:
    """Some measured t2v key carries the request's aspect and any explicit duration and
    resolution (they win over the selection, so a key without them is never reached)."""
    return any(
        mode is Mode.T2V
        and aspect is request.aspect
        and request.duration in (None, duration)
        and request.resolution in (None, resolution)
        for (_, mode, duration, resolution, aspect) in MEASURED_VIDEO_KEYS
    )


def _catalog_value(row: object, name: str) -> object:
    if isinstance(row, dict):
        return cast("dict[str, object]", row).get(name)
    return getattr(row, name, None)


def _read_catalog_field(row: object, *names: str) -> str | None:
    for name in names:
        val = _catalog_value(row, name)
        if isinstance(val, str) and val:
            return val
    return None


def catalog_workflow_id(row: object) -> str | None:
    """The workflow id a catalog row records, under either key, or ``None``."""
    return _read_catalog_field(row, "workflow_id", "flow_workflow_id")


#: The ``source`` a video upscale lays over a catalog row Flow's listing did not confirm (the
#: read off, failed, or naming no routable record): the row may predate an extension (#1900).
UNCONFIRMED = "unconfirmed"
#: The ``source`` of a listed clip Flow's listing names but no route can send: not a video,
#: or an unmeasured aspect slot. Its current workflow is laid over a catalog row, so an older
#: catalogued workflow is never exported at any scale (#1900).
UNROUTABLE = "unroutable"
#: Row sources a 4K upscale (it spends credits) never sends direct.
_MENU_AT_4K = frozenset({"listing", UNCONFIRMED})


def direct_upscale_allowed(
    scale: str, *, flow_host: str, proxy_configured: bool, credit_capped: bool
) -> bool:
    """Whether the scale, host, proxy and credit cap allow a direct video upscale at all,
    whatever the clip."""
    return (
        scale in DIRECT_UPSCALE_SCALES
        and not (scale == "4k" and credit_capped)
        and _is_environment_supported(flow_host=flow_host, proxy_configured=proxy_configured)
    )


def choose_upscale_route(
    scale: str,
    catalog_row: object | None,
    *,
    flow_host: str,
    proxy_configured: bool,
    credit_capped: bool = False,
) -> Route:
    """Decide whether a video upscale request can be served directly over HTTP.

    A capped 4K goes to the menu, whose item carries the quote the cap is checked against. So
    does a 4K of a clip resolved from Flow's listing (``source: listing``): the check for an
    existing export keys on the unmeasured 4K id, and would miss a 4K the menu made. And so
    does a 4K of a catalog row the listing did not confirm (``source: unconfirmed``, #1900).
    A clip the listing names but cannot route (``source: unroutable``) goes to the menu at
    every scale.
    """
    allowed = direct_upscale_allowed(
        scale, flow_host=flow_host, proxy_configured=proxy_configured, credit_capped=credit_capped
    )
    direct = (
        allowed
        and catalog_workflow_id(catalog_row) is not None
        and upscale_aspect_slot(catalog_row) is not None
        and _catalog_value(catalog_row, "source") != UNROUTABLE
        and not (scale == "4k" and _catalog_value(catalog_row, "source") in _MENU_AT_4K)
    )
    return Route.DIRECT if direct else Route.UI


def choose_image_upscale_route(scale: str, *, flow_host: str, proxy_configured: bool) -> Route:
    """Decide whether an image upscale goes over direct HTTP; it needs no catalog row."""
    direct = scale in DIRECT_IMAGE_UPSCALE_SCALES and _is_environment_supported(
        flow_host=flow_host, proxy_configured=proxy_configured
    )
    return Route.DIRECT if direct else Route.UI


def upscale_aspect_slot(row: object) -> int | None:
    """The ``p0UkFb`` aspect slot for a catalogued clip, or ``None`` when unmeasured.

    Resolution is not catalogued: a source Flow will not upscale still surfaces as exit 22.
    """
    aspect = _read_catalog_field(row, "aspect", "aspect_ratio")
    return None if aspect is None else UPSCALE_ASPECT_SLOTS.get(aspect)


def plan_visibility(
    setting: VisibilitySetting | str,
    routes: Iterable[Route],
) -> BrowserVisibility:
    """Plan concrete browser visibility based on configuration and planned routes."""
    try:
        resolved_setting = VisibilitySetting(setting)
    except ValueError:
        resolved_setting = VisibilitySetting.AUTO

    if resolved_setting == VisibilitySetting.HEADLESS:
        return BrowserVisibility.HEADLESS
    if resolved_setting == VisibilitySetting.HEADED:
        return BrowserVisibility.HEADED

    if any(r == Route.UI for r in routes):
        return BrowserVisibility.HEADED
    return BrowserVisibility.HEADLESS
