import json

from indi_allsky.capture_health import capture_error_payload
from indi_allsky.capture_health import capture_health_status
from indi_allsky.capture_health import capture_stale_seconds
from indi_allsky.capture_health import parse_capture_error
from indi_allsky.capture_health import serialize_capture_error


def test_capture_error_serialization_is_safe_and_bounded():
    serialized = serialize_capture_error(
        'Image worker',
        'first line\nsecond line ' + ('x' * 300),
        timestamp=1000,
    )

    payload = parse_capture_error(serialized)

    assert payload['component'] == 'Image worker'
    assert '\n' not in payload['message']
    assert len(payload['message']) == 180
    assert payload['timestamp'] == 1000


def test_capture_error_parser_rejects_invalid_payloads():
    assert parse_capture_error('not-json') is None
    assert parse_capture_error(json.dumps({'component': 'Image worker'})) is None
    assert parse_capture_error(json.dumps({
        'component': 'Image worker',
        'message': 'failed',
        'timestamp': float('nan'),
    })) is None


def test_capture_stale_threshold_uses_active_capture_period():
    config = {
        'CCD_EXPOSURE_MAX': 30,
        'EXPOSURE_PERIOD': 120,
        'EXPOSURE_PERIOD_DAY': 10,
    }

    assert capture_stale_seconds(config, night=True) == 240
    assert capture_stale_seconds(config, night=False) == 60


def test_worker_error_remains_active_until_a_new_image_succeeds():
    failure = capture_error_payload('Image worker', 'failed', timestamp=100)

    failed_health = capture_health_status(
        now_timestamp=130,
        latest_success_timestamp=90,
        failure=failure,
        stale_seconds=60,
    )

    assert failed_health['status'] == 'error'
    assert failed_health['reason'] == 'worker_error'
    assert 'Image worker stopped unexpectedly 30 seconds ago.' in failed_health['message']
    assert 'Last successful image: 40 seconds ago.' in failed_health['message']


    recovered_health = capture_health_status(
        now_timestamp=130,
        latest_success_timestamp=110,
        failure=failure,
        stale_seconds=60,
    )

    assert recovered_health['status'] == 'ok'
    assert recovered_health['message'] == ''


def test_stale_capture_is_reported_after_dynamic_threshold():
    health = capture_health_status(
        now_timestamp=200,
        latest_success_timestamp=100,
        failure=None,
        stale_seconds=60,
    )

    assert health['status'] == 'error'
    assert health['reason'] == 'stale_image'
    assert '1 minute' in health['message']


def test_intentionally_inactive_capture_suppresses_old_failures():
    health = capture_health_status(
        now_timestamp=200,
        latest_success_timestamp=100,
        failure=capture_error_payload('Capture worker', 'failed', timestamp=150),
        stale_seconds=60,
        capture_expected=False,
    )

    assert health['status'] == 'ok'


def test_camera_status_error_is_reported():
    health = capture_health_status(
        now_timestamp=200,
        latest_success_timestamp=190,
        failure=None,
        stale_seconds=60,
        system_error='Capture unavailable: camera error.',
    )

    assert health['status'] == 'error'
    assert health['reason'] == 'system_error'
    assert health['message'] == 'Capture unavailable: camera error.'


def _current_night_method():
    import ast
    import math
    from datetime import datetime, timezone
    from pathlib import Path

    import ephem

    path = Path(__file__).resolve().parents[2] / 'indi_allsky' / 'flask' / 'views.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JsonLatestImageView')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_currentNight')
    namespace = {'ephem': ephem, 'math': math, 'datetime': datetime, 'timezone': timezone}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_currentNight']


def _sun_altitude(latitude, longitude):
    import math
    from datetime import datetime, timezone

    import ephem

    obs = ephem.Observer()
    obs.lat, obs.lon = math.radians(latitude), math.radians(longitude)
    obs.pressure = 0
    obs.date = datetime.now(tz=timezone.utc)
    sun = ephem.Sun()
    sun.compute(obs)
    return math.degrees(sun.alt)


def test_capture_health_uses_current_night_not_the_rendered_page_value():
    from types import SimpleNamespace

    current_night = _current_night_method()
    latitude, longitude = 50.0, 8.0
    altitude = _sun_altitude(latitude, longitude)
    night_view = SimpleNamespace(camera=SimpleNamespace(
        latitude=latitude, longitude=longitude, elevation=None, nightSunAlt=altitude + 5))
    day_view = SimpleNamespace(camera=SimpleNamespace(
        latitude=latitude, longitude=longitude, elevation=0, nightSunAlt=altitude - 5))

    # The page value passed as fallback is ignored when the location is known.
    assert current_night(night_view, False) is True
    assert current_night(day_view, True) is False


def test_capture_health_night_falls_back_without_a_location():
    from types import SimpleNamespace

    current_night = _current_night_method()
    view = SimpleNamespace(camera=SimpleNamespace(
        latitude=None, longitude=None, elevation=None, nightSunAlt=-6))
    assert current_night(view, True) is True
    assert current_night(view, False) is False
