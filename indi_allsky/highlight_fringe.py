"""Reduce narrow purple and blue excess beside bright, contrasting edges.

This operates on displayed BGR before sharpening and preserves BT.601 display
luma apart from integer rounding. Daytime eligibility belongs to the caller:
small blue details beside bright features cannot always be distinguished from
fringing using one image.
"""
import cv2
import numpy


_LUMA = numpy.array([0.114, 0.587, 0.299], dtype=numpy.float32)
_NEAR_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
_CONTRAST_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_COLOUR_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_BROAD_KERNEL = numpy.ones((9, 9), dtype=numpy.uint8)
# A correction needs a near-white pixel within the 17-pixel ellipse and its
# sigma-0.8 blur: 8 + 3 pixels. Its inputs reach 24 pixels farther.
_REACH = 11
_PADDING = 24
_REACH_KERNEL = numpy.ones((2 * _REACH + 1, 2 * _REACH + 1), dtype=numpy.uint8)
_MAX_ZONES = 64


def _thin_excess(colour):
    broad = cv2.morphologyEx(colour, cv2.MORPH_OPEN, _COLOUR_KERNEL)
    # Include corners and borders of broad colour, not just its eroded core.
    broad = cv2.dilate(broad, _BROAD_KERNEL)
    return numpy.maximum(colour - broad, 0)


def _correct(image, minimum):
    """Corrected uint8/uint16 BGR for one region, or None when nothing applies."""
    original = image
    if image.dtype == numpy.uint8:
        original = original.astype(numpy.uint16) * 257
    source = original.astype(numpy.float32) / 65535
    white = minimum.astype(numpy.float32)
    if image.dtype == numpy.uint8:
        white *= 257
    white = numpy.clip((white / 65535 - 0.94) / 0.04, 0, 1)
    near = cv2.dilate(white, _NEAR_KERNEL)
    near = cv2.GaussianBlur(near, (0, 0), 0.8)
    luma = source @ _LUMA
    contrast = cv2.dilate(luma, _CONTRAST_KERNEL) - cv2.erode(luma, _CONTRAST_KERNEL)
    contrast = numpy.clip((contrast - 0.03) / 0.10, 0, 1)
    if not numpy.any((near > 0) & (contrast > 0)):
        return None

    purple = numpy.maximum(numpy.minimum(source[:, :, 0], source[:, :, 2]) - source[:, :, 1], 0)
    if numpy.any(purple):
        correction = 0.9 * near * contrast * _thin_excess(purple)
        source[:, :, 0] -= 0.587 * correction
        source[:, :, 1] += 0.413 * correction
        source[:, :, 2] -= 0.587 * correction
        # Preserve the reviewed intermediate rounding before measuring blue.
        corrected = numpy.rint(source * 65535).astype(numpy.uint16)
        source = corrected.astype(numpy.float32) / 65535

    blue = numpy.maximum(source[:, :, 0] - numpy.maximum(source[:, :, 1], source[:, :, 2]), 0)
    if numpy.any(blue):
        correction = numpy.minimum(blue, 0.85 * near * contrast * _thin_excess(blue))
        source[:, :, 0] -= 0.886 * correction
        source[:, :, 1] += 0.114 * correction
        source[:, :, 2] += 0.114 * correction
    corrected = numpy.rint(source * 65535).astype(numpy.uint16)
    if image.dtype == numpy.uint8:
        corrected = cv2.convertScaleAbs(corrected, alpha=255.0 / 65535.0)
    return corrected


def _padded(x, y, width, height, padding, shape):
    return (max(0, y - padding), min(shape[0], y + height + padding),
            max(0, x - padding), min(shape[1], x + width + padding))


def reduce_highlight_fringes(image):
    """Return corrected uint8/uint16 BGR, leaving the input unchanged."""
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return image
    if image.dtype not in (numpy.uint8, numpy.uint16):
        return image

    maximum = numpy.iinfo(image.dtype).max
    minimum = numpy.minimum(image[:, :, 0], image[:, :, 1])
    numpy.minimum(minimum, image[:, :, 2], out=minimum)
    bright = (minimum > int(0.94 * maximum)).astype(numpy.uint8)
    x, y, width, height = cv2.boundingRect(bright)
    if not width or not height:
        return image

    # Separate highlights are corrected one by one. Work between them, such as
    # the sky between the Sun and a bright cloud, could not change any pixel.
    y1, y2, x1, x2 = _padded(x, y, width, height, _REACH + _PADDING, image.shape)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(bright[y1:y2, x1:x2], _REACH_KERNEL), connectivity=8)
    zones = []
    if count - 1 <= _MAX_ZONES:
        for label in range(1, count):
            left, top, zone_width, zone_height = stats[label, :4]
            zones.append((label, x1 + left, y1 + top, zone_width, zone_height))
        area = sum((zone[3] + 2 * _PADDING) * (zone[4] + 2 * _PADDING) for zone in zones)
        if area >= (width + 2 * _PADDING) * (height + 2 * _PADDING):
            zones = []
    if not zones:
        # Many or overlapping highlights: one region covers them all.
        zones = [(None, x, y, width, height)]

    result = None
    for label, left, top, zone_width, zone_height in zones:
        # Include the full dependencies of the highlight and colour neighbourhoods.
        r1, r2, c1, c2 = _padded(left, top, zone_width, zone_height, _PADDING, image.shape)
        corrected = _correct(image[r1:r2, c1:c2], minimum[r1:r2, c1:c2])
        if corrected is None:
            continue
        target = image[r1:r2, c1:c2]
        if label is None:
            changed = corrected != target
        else:
            # Pixels of other highlights in this rectangle belong to their own zone.
            changed = (corrected != target) & (labels[r1 - y1:r2 - y1, c1 - x1:c2 - x1] == label)[:, :, None]
        if not changed.any():
            continue
        if result is None:
            result = image.copy()
        numpy.copyto(result[r1:r2, c1:c2], corrected, where=changed)
    return image if result is None else result
