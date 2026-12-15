"""
High-altitude balloon trajectory predictor using ECMWF open data.

1) Downloads wind + geopotential height on pressure levels for many forecast steps
2) Builds a fast wind(t, lat, lon, alt) lookup from the 4D field (plain numpy)
3) Simulates ascent -> float -> descent (optional simple altitude steering)
4) Prints the landing point, saves track.csv, balloon_track.png and wind_<lvl>hPa.png

Install first:
    py -m pip install ecmwf-opendata xarray cfgrib eccodes ecmwflibs matplotlib numpy

All forecast times are UTC (Vancouver is UTC-8 in winter, UTC-7 in summer).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from ecmwf.opendata import Client

# ======================= settings you can change =======================
FILENAME = "wind.grib2"
STEPS = list(range(0, 37, 3))       # forecast hours to download (3-hourly up to 144, 6-hourly after)
# Open data pressure levels, dense through the stratosphere where you will float
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
REDOWNLOAD = False          # False = reuse wind.grib2 if it exists. Set True to fetch the newest
                            # forecast run (or whenever STEPS / LEVELS change).

# Launch
LAT = 49.2                          # Chilliwack area
LON = -121.9                        # -180..180
GROUND_ALT = 10.0                   # m above sea level
LAUNCH_TIME = None                  # e.g. "2026-12-06T18:00" (UTC). None = first forecast time + 6 h

# Region kept in memory (the downloaded file is global; this crops after loading).
# Make it big enough for the drift you expect.
LAT_MIN, LAT_MAX = 25.0, 75.0
LON_MIN, LON_MAX = -180.0, -40.0

# Flight model (prescribed for now; replace with buoyancy model later)
ASCENT_RATE = 5.0                   # m/s
FLOAT_ALT = 18000.0                 # m (initial float altitude; steering may change it)
FLOAT_HOURS = 8.0
DESCENT_RATE_SEA = 6.0              # m/s at sea level (scales up with altitude)
DT = 60                             # s, integration step

# Optional steering.
#   "auto"        -> pick a target this forecast can actually reach (see pick_reachable_target)
#   (lat, lon)    -> your own target, e.g. (49.5, -116.0)
#   None          -> no steering, just float at FLOAT_ALT
# Heads-up: at mid-latitudes in winter the winds above 10 km are westerly, so the balloon
# can only be steered to places EAST of the launch site (roughly 300-600 km for 8 h floats).
STEER_TARGET = (49.94051890241861, -116.14585930262382)
STEER_ALTS = np.arange(10000, 20001, 1000)   # candidate float altitudes (m)
STEER_INTERVAL_H = 1.0              # how often to re-decide (hours)
ACTUATOR_RATE = 2.0                 # m/s max vertical speed while changing float altitude

MAP_LEVEL = 300                     # hPa, for the wind map (must be in LEVELS)
# =======================================================================

R_EARTH = 6371000.0
DIM_ORDER = ("valid_time", "isobaricInhPa", "latitude", "longitude")


# ------------------------------ data ------------------------------
def download():
    if os.path.exists(FILENAME) and not REDOWNLOAD:
        print(f"Using existing {FILENAME}")
        return
    client = Client("ecmwf", beta=False)
    # No date/time given -> latest available forecast run
    client.retrieve(
        stream="oper",
        type="fc",
        step=STEPS,
        levtype="pl",
        levelist=LEVELS,
        param=["gh", "u", "v"],
        target=FILENAME,
    )
    print(f"Downloaded {FILENAME}")


def load():
    ds = xr.open_dataset(
        FILENAME,
        engine="cfgrib",
        backend_kwargs={
            "filter_by_keys": {"typeOfLevel": "isobaricInhPa"},
            "indexpath": "",
        },
    )
    # longitude -> -180..180 ascending, latitude ascending
    ds = ds.assign_coords(longitude=((ds.longitude + 180) % 360) - 180)
    ds = ds.sortby("longitude").sortby("latitude")
    # crop to region, then pull into memory
    ds = ds.sel(latitude=slice(LAT_MIN, LAT_MAX), longitude=slice(LON_MIN, LON_MAX))
    # index by real clock time instead of forecast step
    if "step" not in ds.dims:
        raise SystemExit(
            f"{FILENAME} holds only one forecast step (probably left over from an older "
            "script). Delete it or set REDOWNLOAD = True, then run again."
        )
    ds = ds.swap_dims({"step": "valid_time"}).sortby("valid_time")
    ds = ds[["gh", "u", "v"]].astype("float32").load()
    return ds


# ------------------------------ wind ------------------------------
_cache = {}


def _grid(ds):
    """Pull the fields out of xarray once; every wind() call then uses plain numpy."""
    c = _cache.get(id(ds))
    if c is None:
        t0 = ds.valid_time.values[0]
        c = _cache[id(ds)] = dict(
            t0=t0,
            T=(ds.valid_time.values - t0) / np.timedelta64(1, "s"),
            LA=ds.latitude.values,
            LO=ds.longitude.values,
            GH=ds.gh.transpose(*DIM_ORDER).values,   # (time, level, lat, lon)
            U=ds.u.transpose(*DIM_ORDER).values,
            V=ds.v.transpose(*DIM_ORDER).values,
        )
    return c


def _bracket(axis, x):
    i = min(np.searchsorted(axis, x, "right") - 1, len(axis) - 2)
    f = (x - axis[i]) / (axis[i + 1] - axis[i])
    return i, np.array([1 - f, f])


def wind(ds, t, lat, lon, alt):
    """Return (u, v) in m/s at time t, position, altitude (m). None if outside data.

    Trilinear interpolation in time/lat/lon on every pressure level, then linear
    interpolation in altitude through the geopotential heights of those levels.
    """
    c = _grid(ds)
    T, LA, LO = c["T"], c["LA"], c["LO"]
    ts = (t - c["t0"]) / np.timedelta64(1, "s")
    if not (T[0] <= ts <= T[-1] and LA[0] <= lat <= LA[-1] and LO[0] <= lon <= LO[-1]):
        return None

    i, wt = _bracket(T, ts)
    j, wy = _bracket(LA, lat)
    k, wx = _bracket(LO, lon)
    gh, u, v = [
        np.einsum("t,y,x,tlyx->l", wt, wy, wx, A[i:i + 2, :, j:j + 2, k:k + 2])
        for A in (c["GH"], c["U"], c["V"])
    ]
    if np.isnan(gh).any() or np.isnan(u).any() or np.isnan(v).any():
        return None
    order = np.argsort(gh)
    gh, u, v = gh[order], u[order], v[order]
    # np.interp clamps outside the data range (top is 50 hPa, roughly 20 km)
    return float(np.interp(alt, gh, u)), float(np.interp(alt, gh, v))


def air_density(alt):
    return 1.225 * np.exp(-alt / 8500.0)   # crude; swap for ISA or forecast later


def move(lat, lon, u, v, dt):
    lat_new = lat + np.degrees(v * dt / R_EARTH)
    lon_new = lon + np.degrees(u * dt / (R_EARTH * np.cos(np.radians(lat))))
    return lat_new, lon_new


def dist_m(lat1, lon1, lat2, lon2):
    dy = np.radians(lat2 - lat1) * R_EARTH
    dx = np.radians(lon2 - lon1) * R_EARTH * np.cos(np.radians((lat1 + lat2) / 2))
    return float(np.hypot(dx, dy))


# ----------------------------- steering -----------------------------
def predict_landing(ds, t, lat, lon, alt, cand, float_end, t_max, dt=300):
    """Where would the balloon land if it flew to `cand` metres now, held there until
    float_end, then descended? Includes the actuator's limited climb/sink rate."""
    while t < float_end:
        alt += np.clip(cand - alt, -ACTUATOR_RATE * dt, ACTUATOR_RATE * dt)
        w = wind(ds, t, lat, lon, alt)
        if w is None:
            return None
        lat, lon = move(lat, lon, w[0], w[1], dt)
        t = t + np.timedelta64(dt, "s")
    while alt > GROUND_ALT:
        vd = DESCENT_RATE_SEA * np.sqrt(1.225 / air_density(alt))
        w = wind(ds, t, lat, lon, alt)
        if w is None:
            return None
        lat, lon = move(lat, lon, w[0], w[1], dt)
        alt -= vd * dt
        t = t + np.timedelta64(dt, "s")
    return lat, lon


def make_steering(ds, target):
    """Predictive steering: every decision, pick the float altitude whose predicted
    landing point (hold until float ends, then descend) is closest to the target."""
    tlat, tlon = target
    t_max = ds.valid_time.max().values

    def choose_alt(t, lat, lon, alt, float_end):
        best_alt, best_d = alt, np.inf
        for cand in STEER_ALTS:
            end = predict_landing(ds, t, lat, lon, alt, float(cand), float_end, t_max)
            if end is None:
                continue
            d = dist_m(end[0], end[1], tlat, tlon)
            if d < best_d:
                best_alt, best_d = float(cand), d
        return best_alt

    return choose_alt


def pick_reachable_target(ds, launch_time, lat, lon):
    """Fly one unsteered balloon per candidate float altitude and see where each lands.

    The landing points form the region steering can actually reach (wind shear is the
    only 'engine'). The target is the middle of that region, so it is reachable with
    margin on both sides.
    """
    print("\nReachable landing points (fixed float altitude, no steering):")
    ends = []
    for alt in STEER_ALTS:
        tr = simulate(ds, launch_time, lat, lon, choose_alt=None, float_alt=float(alt), quiet=True)
        la, lo = tr[-1][1], tr[-1][2]
        if tr[-1][4] != "landed":
            continue
        ends.append((float(alt), la, lo))
        print(f"  float {alt / 1000:4.0f} km -> {la:6.2f}N {lo:8.2f}E   "
              f"({dist_m(lat, lon, la, lo) / 1000:4.0f} km from launch)")
    if not ends:
        raise SystemExit("No candidate float altitude produced a complete flight; "
                         "check the forecast window and region bounds.")
    tlat = float(np.median([e[1] for e in ends]))
    tlon = float(np.median([e[2] for e in ends]))
    print(f"Auto target (middle of reachable set): {tlat:.2f}N {tlon:.2f}E")
    return tlat, tlon


# --------------------------- simulation ---------------------------
def simulate(ds, launch_time, lat, lon, choose_alt=None, float_alt=FLOAT_ALT, quiet=False):
    t = np.datetime64(launch_time, "ns")
    t_end = ds.valid_time.max().values
    if not (ds.valid_time.min().values <= t <= t_end):
        raise ValueError("Launch time is outside the forecast window")

    alt = GROUND_ALT
    phase = "ascent"
    target_alt = float_alt
    float_end = None
    next_decision = None
    track = [(t, lat, lon, alt, phase)]

    while True:
        w = wind(ds, t, lat, lon, alt)
        if w is None:
            if not quiet:
                print("Balloon left the loaded region; widen LAT/LON bounds.")
            break
        lat, lon = move(lat, lon, w[0], w[1], DT)

        if phase == "ascent":
            alt += ASCENT_RATE * DT
            if alt >= target_alt:
                alt, phase = target_alt, "float"
                float_end = t + np.timedelta64(int(FLOAT_HOURS * 3600), "s")
                next_decision = t
        elif phase == "float":
            if choose_alt is not None and t >= next_decision:
                target_alt = choose_alt(t, lat, lon, alt, float_end)
                next_decision = t + np.timedelta64(int(STEER_INTERVAL_H * 3600), "s")
                if not quiet:
                    print(f"  {np.datetime_as_string(t, unit='m')} UTC  steer -> "
                          f"{target_alt / 1000:4.1f} km   at {lat:.2f}N {lon:.2f}E", flush=True)
            step = ACTUATOR_RATE * DT
            alt += np.clip(target_alt - alt, -step, step)
            if t >= float_end:
                phase = "descent"
        else:  # descent: speed scales with 1/sqrt(density)
            vd = DESCENT_RATE_SEA * np.sqrt(1.225 / air_density(alt))
            alt -= vd * DT
            if alt <= GROUND_ALT:
                alt = GROUND_ALT
                t += np.timedelta64(DT, "s")
                track.append((t, lat, lon, alt, "landed"))
                break

        t += np.timedelta64(DT, "s")
        track.append((t, lat, lon, alt, phase))
        if t >= t_end:
            if not quiet:
                print("Ran out of forecast data before landing; increase STEPS.")
            break
    return track


# ----------------------------- outputs -----------------------------
def wind_profile(ds, t, lat, lon):
    pt = ds.interp(valid_time=t, latitude=lat, longitude=lon)
    speed = np.hypot(pt.u, pt.v)
    direction = np.degrees(np.arctan2(-pt.u, -pt.v)) % 360   # direction wind comes FROM
    print(f"\nWind profile at {np.datetime_as_string(t, unit='h')} UTC, {lat:.2f}N, {lon:.2f}E")
    print(" hPa   altitude   speed    from")
    for lev in pt.isobaricInhPa.values:
        s = float(speed.sel(isobaricInhPa=lev))
        d = float(direction.sel(isobaricInhPa=lev))
        h = float(pt.gh.sel(isobaricInhPa=lev))
        print(f"{int(lev):5d}  {h:7.0f} m  {s:5.1f} m/s  {d:3.0f} deg")


def wind_map(ds, t):
    sub = ds.sel(isobaricInhPa=MAP_LEVEL).interp(valid_time=t)
    spd = np.hypot(sub.u, sub.v)
    plt.figure(figsize=(10, 6))
    cf = plt.contourf(sub.longitude, sub.latitude, spd, levels=20, cmap="viridis")
    plt.colorbar(cf, label="Wind speed (m/s)")
    plt.quiver(sub.longitude.values[::8], sub.latitude.values[::8],
               sub.u.values[::8, ::8], sub.v.values[::8, ::8], color="white")
    plt.plot(LON, LAT, "r*", markersize=15)
    plt.title(f"Wind at {MAP_LEVEL} hPa, {np.datetime_as_string(t, unit='h')} UTC")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    out = f"wind_{MAP_LEVEL}hPa.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def save_track(track):
    with open("track.csv", "w") as f:
        f.write("time_utc,lat,lon,alt_m,phase\n")
        for t, la, lo, al, ph in track:
            f.write(f"{np.datetime_as_string(t, unit='s')},{la:.5f},{lo:.5f},{al:.0f},{ph}\n")
    print("Saved track.csv")


def plot_track(track, target=None):
    t = np.array([r[0] for r in track])
    lat = np.array([r[1] for r in track])
    lon = np.array([r[2] for r in track])
    alt = np.array([r[3] for r in track])
    hours = (t - t[0]) / np.timedelta64(1, "h")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sc = ax1.scatter(lon, lat, c=alt / 1000, s=4, cmap="plasma")
    fig.colorbar(sc, ax=ax1, label="Altitude (km)")
    ax1.plot(lon[0], lat[0], "g^", markersize=12, label="Launch")
    ax1.plot(lon[-1], lat[-1], "rx", markersize=12, label="Landing")
    if target:
        ax1.plot(target[1], target[0], "b*", markersize=14, label="Target")
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("Ground track")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(hours, alt / 1000)
    ax2.set_xlabel("Hours since launch")
    ax2.set_ylabel("Altitude (km)")
    ax2.set_title("Altitude profile")
    ax2.grid(alpha=0.3)

    fig.savefig("balloon_track.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved balloon_track.png")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    download()
    ds = load()
    print(f"Forecast window: {np.datetime_as_string(ds.valid_time.min().values, unit='h')} to "
          f"{np.datetime_as_string(ds.valid_time.max().values, unit='h')} UTC")

    launch = (np.datetime64(LAUNCH_TIME, "ns") if LAUNCH_TIME
              else ds.valid_time.min().values + np.timedelta64(6, "h"))

    wind_profile(ds, launch, LAT, LON)
    wind_map(ds, launch)

    if STEER_TARGET == "auto":
        target = pick_reachable_target(ds, launch, LAT, LON)
    else:
        target = STEER_TARGET
    steering = make_steering(ds, target) if target else None

    print("\nSimulating flight...")
    track = simulate(ds, launch, LAT, LON, choose_alt=steering)

    t_end, la, lo, _, _ = track[-1]
    flight_h = (t_end - track[0][0]) / np.timedelta64(1, "h")
    print(f"\nLaunch: {LAT:.3f}N, {LON:.3f}E at {np.datetime_as_string(launch, unit='m')} UTC")
    print(f"End:    {la:.3f}N, {lo:.3f}E after {flight_h:.1f} h")
    print(f"Distance flown: {dist_m(LAT, LON, la, lo) / 1000:.0f} km")
    if target:
        print(f"Target: {target[0]:.3f}N, {target[1]:.3f}E")
        print(f"Miss distance from target: {dist_m(la, lo, *target) / 1000:.0f} km")

    save_track(track)
    plot_track(track, target)
    print("Done")