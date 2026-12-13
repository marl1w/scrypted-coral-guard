"""Where the sun is (0.3.70): the NOAA solar-position equations in plain Python, no dependency, about a minute of accuracy between 1900 and
2100 (enough to tell day from night). Times are epoch milliseconds (UTC), so no time zone is needed; latitude north and longitude east positive."""
import math

DAY_MS = 86400_000


def _sun(jd):
    """-> (declination in degrees, equation of time in minutes) at Julian day jd."""
    jc = (jd - 2451545.0) / 36525.0
    lon = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    m = math.radians(anom)
    ctr = math.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + math.sin(2 * m) * (0.019993 - 0.000101 * jc) + math.sin(3 * m) * 0.000289
    omega = math.radians(125.04 - 1934.136 * jc)
    app = math.radians(lon + ctr - 0.00569 - 0.00478 * math.sin(omega))
    obliq = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0 + 0.00256 * math.cos(omega)
    e = math.radians(obliq)
    decl = math.degrees(math.asin(math.sin(e) * math.sin(app)))
    y = math.tan(e / 2) ** 2
    l2 = math.radians(2 * lon)
    eot = 4.0 * math.degrees(y * math.sin(l2) - 2 * ecc * math.sin(m) + 4 * ecc * y * math.sin(m) * math.cos(l2)
                             - 0.5 * y * y * math.sin(2 * l2) - 1.25 * ecc * ecc * math.sin(2 * m))
    return decl, eot


def _jd(t_ms):
    return t_ms / DAY_MS + 2440587.5


def elevation(t_ms, lat, lon):
    """Geometric elevation of the sun's centre above the horizon, in degrees, at epoch time t_ms seen from (lat, lon)."""
    decl, eot = _sun(_jd(t_ms))
    minutes = (t_ms % DAY_MS) / 60000.0
    ha = math.radians(((minutes + eot + 4.0 * lon) % 1440.0) / 4.0 - 180.0)
    la, de = math.radians(lat), math.radians(decl)
    c = math.sin(la) * math.sin(de) + math.cos(la) * math.cos(de) * math.cos(ha)
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, c))))


def sun_times(t_ms, lat, lon, depression=0.833):
    """(sunrise_ms, sunset_ms) of the UTC day containing t_ms: the moments the sun's centre is `depression` degrees below the horizon
    (0.833 = the visible sunrise/sunset, refraction and the sun's radius; 6 = civil dawn/dusk). None when the sun does not cross that line
    that day (polar day or night)."""
    day0 = t_ms - t_ms % DAY_MS
    out = []
    for sign in (-1, 1):
        t = day0 + DAY_MS / 2 - 4.0 * lon * 60000.0                     # first guess: local mean noon, then refine twice at the event itself
        for _ in range(3):
            decl, eot = _sun(_jd(t))
            la, de = math.radians(lat), math.radians(decl)
            c = (math.cos(math.radians(90.0 + depression)) - math.sin(la) * math.sin(de)) / (math.cos(la) * math.cos(de))
            if not -1.0 <= c <= 1.0:
                return None
            noon = day0 + (720.0 - 4.0 * lon - eot) * 60000.0
            t = noon + sign * 4.0 * math.degrees(math.acos(c)) * 60000.0
        out.append(t)
    return out[0], out[1]
