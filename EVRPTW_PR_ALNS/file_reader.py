# file_reader.py
import string
from typing import Any, Dict
import pandas as pd
import numpy as np
import math
import statistics
import os
import xml.etree.ElementTree as ET

"""
This module provides two loaders:
  - get_parameters_montoya_xml(xml_path): Montoya E-VRP-NL XML instances
  - get_parameters(txt_path, num=0, wireless_coverage="none"): Schneider-style TXT
Both return dicts compatible with your current codebase.

Common keys returned:
  Q, C, g, h, v
  clients, stations, all_nodes
  depot_start, depot_end
  demand, ready_time, due_date, service_time
  arcs, times, normal_times
  locations, original_stations
  std, mean, time_series

Extra for E-VRP-NL:
  cs_profiles         # {cs_type: [(energy, cumulative_time), ...]}
  station_type        # {station_name: cs_type}
  pl_time_between     # callable(profile, e_from, e_to) -> charge time
  max_travel_time     # float hours (from XML)
Wireless fields are disabled for XML (E-VRP-NL baseline).
"""

# ----------------------- Helpers for PL charging ------------------------ #

def _pl_time_between(profile, e_from, e_to):
    """
    Time to raise energy from e_from to e_to along a piecewise-linear
    cumulative function T(e) given by list [(E_k, T_k)] with E non-decreasing.
    """
    if e_to <= e_from:
        return 0.0
    e_min, e_max = profile[0][0], profile[-1][0]
    ef = max(e_min, min(e_from, e_max))
    et = max(e_min, min(e_to,   e_max))
    if et <= ef:
        return 0.0

    t = 0.0
    for (e1, t1), (e2, t2) in zip(profile, profile[1:]):
        if et <= e1 or ef >= e2:
            continue
        lo = max(ef, e1)
        hi = min(et, e2)
        if hi > lo:
            slope = (t2 - t1) / (e2 - e1)  # dt/de on this segment
            t += slope * (hi - lo)
    return t

# ---------------------- Montoya XML loader (E-VRP-NL) ------------------- #

def get_parameters_montoya_xml(xml_path: str, num: int = 0) -> Dict[str, Any]:
    """
    Parse a Montoya E-VRP-NL XML instance into the parameter dict your ALNS expects.
    Reads:
      - Nodes (depot/customers/stations), coords, station cs_type
      - Fleet profile: departure/arrival, max_travel_time, speed_factor (v)
      - Custom: consumption_rate (h), battery_capacity (Q), piecewise-linear charging_functions
      - Requests: service_time (TWs optional; default [0,+inf))
    Builds Euclidean distances and travel times using v, and disables wireless.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # -------- network / nodes -------- #
    nodes_info = []
    for n in root.findall(".//network/nodes/node"):
        nid   = int(n.attrib["id"])
        ntype = int(n.attrib["type"])  # 0 depot, 1 customer, 2 station
        x = float(n.find("cx").text)
        y = float(n.find("cy").text)
        cs_type = None
        c = n.find("custom")
        if c is not None:
            t = c.find("cs_type")
            if t is not None and t.text is not None:
                cs_type = t.text.strip()
        nodes_info.append((nid, ntype, x, y, cs_type))

    depots = [nid for (nid, t, *_rest) in nodes_info if t == 0]
    if len(depots) != 1:
        raise ValueError(f"Expected exactly 1 depot, found {len(depots)}")
    depot_id = depots[0]

    # -------- fleet / vehicle profile -------- #
    vp = root.find(".//fleet/vehicle_profile")
    if vp is None:
        raise ValueError("fleet/vehicle_profile not found in XML")

    dep_node = int(vp.find("departure_node").text)
    arr_node = int(vp.find("arrival_node").text)
    max_travel_time = float(vp.find("max_travel_time").text)

    speed_factor = vp.find("speed_factor")
    v = float(speed_factor.text) if speed_factor is not None else 1.0

    vcustom = vp.find("custom")
    if vcustom is None:
        raise ValueError("fleet/vehicle_profile/custom not found in XML")

    h = float(vcustom.find("consumption_rate").text)        # energy per distance
    Q = float(vcustom.find("battery_capacity").text)        # battery capacity

    # charging_functions: piecewise-linear cumulative time by cs_type
    cs_profiles: Dict[str, list] = {}
    ch_funcs = vcustom.find("charging_functions")
    if ch_funcs is not None:
        for fun in ch_funcs.findall("function"):
            cst = fun.attrib.get("cs_type", "default").strip().lower()
            bp_list = []
            for bp in fun.findall("breakpoint"):
                e = float(bp.find("battery_level").text)
                t = float(bp.find("charging_time").text)
                bp_list.append((e, t))
            bp_list.sort(key=lambda x: x[0])
            if not bp_list or bp_list[0][0] > 0.0:
                bp_list = [(0.0, 0.0)] + bp_list
            if bp_list[-1][0] < Q:
                # if last E < Q, extend linearly to (Q, T_at_Q) assuming last seg slope
                (e1, t1), (e2, t2) = bp_list[-2], bp_list[-1]
                slope = (t2 - t1) / (e2 - e1) if e2 > e1 else 0.0
                bp_list.append((Q, t2 + slope * (Q - e2)))
            cs_profiles[cst] = bp_list

    # -------- defaults for service & (optional) time windows -------- #
    service_time = {}
    ready_time   = {}
    due_date     = {}
    def_tw_open, def_tw_close = 0.0, 1e12

    # initialize defaults for all nodes; overwrite for customers below
    # naming convention used everywhere else in your code:
    dep_start_name = "D0"
    dep_end_name   = "D0_end"

    # build name maps and initial attr dicts
    locations = {}
    station_type: Dict[str, str] = {}
    clients, stations = [], []

    for nid, ntype, x, y, cstype in nodes_info:
        if ntype == 0:
            locations[dep_start_name] = (x, y)
            locations[dep_end_name]   = (x, y)
            for nm in (dep_start_name, dep_end_name):
                service_time[nm] = 0.0
                ready_time[nm]   = def_tw_open
                due_date[nm]     = def_tw_close
        elif ntype == 1:
            cname = f"C{nid}"
            clients.append(cname)
            locations[cname] = (x, y)
            service_time[cname] = 0.0
            ready_time[cname]   = def_tw_open
            due_date[cname]     = def_tw_close
        else:
            sname = f"S{nid}"
            stations.append(sname)
            locations[sname] = (x, y)
            station_type[sname] = (cstype or "fast").lower()
            service_time[sname] = 0.0
            ready_time[sname]   = def_tw_open
            due_date[sname]     = def_tw_close

    # overwrite service times (and optionally TWs) for customers from <requests>
    for req in root.findall(".//requests/request"):
        node = int(req.attrib.get("node", req.attrib.get("id")))
        name = f"C{node}" if node != depot_id else dep_start_name
        st = req.find("service_time")
        if st is not None and st.text is not None:
            service_time[name] = float(st.text)
        tw_open  = req.find("tw_open")
        tw_close = req.find("tw_close")
        if tw_open is not None and tw_open.text is not None:
            ready_time[name] = float(tw_open.text)
        if tw_close is not None and tw_close.text is not None:
            due_date[name] = float(tw_close.text)

    all_nodes = list(locations.keys())
    original_stations = stations[:]

    # -------- distances & times -------- #
    arcs  = {}
    times = {}
    for i in all_nodes:
        xi, yi = locations[i]
        for j in all_nodes:
            xj, yj = locations[j]
            d = math.hypot(xi - xj, yi - yj)
            arcs[(i, j)]  = d
            times[(i, j)] = d / v  # hours

    # -------- demand (Montoya baseline usually 0) -------- #
    demand = {k: 0.0 for k in all_nodes}

    # -------- stats used elsewhere in your code -------- #
    travel_time_series = [due_date[c] - ready_time[c] for c in clients] if clients else [1.0]
    if len(travel_time_series) <= 1:
        std_val  = 1.0
        mean_val = travel_time_series[0] if travel_time_series else 1.0
    else:
        std_val  = statistics.stdev(travel_time_series)
        mean_val = statistics.mean(travel_time_series)

    # -------- wireless disabled for E-VRP-NL -------- #
    wireless_coverage = {}
    wireless_charge   = {}
    net_energy_consumption = {}
    for i in all_nodes:
        for j in all_nodes:
            wireless_coverage[(i, j)] = 0.0
            wireless_charge[(i, j)]   = 0.0
            net_energy_consumption[(i, j)] = h * arcs[(i, j)]

    parameters = dict(
        # core vehicle/energy
        Q=Q, C=9.99e11, g=1.0, h=h, v=v,
        max_travel_time=max_travel_time,
        # sets
        clients=clients, stations=stations, all_nodes=all_nodes,
        depot_start=[dep_start_name], depot_end=[dep_end_name],
        # attributes
        demand=demand, ready_time=ready_time, due_date=due_date, service_time=service_time,
        arcs=arcs, times=times, normal_times=times.copy(),
        locations=locations, original_stations=original_stations, final_data=None,
        # stats
        std=std_val, mean=mean_val, time_series=travel_time_series,
        # wireless (off)
        w_charge_rate=0.0,
        wireless_coverage=wireless_coverage,
        wireless_charge=wireless_charge,
        net_energy_consumption=net_energy_consumption,
        coverage_level="none", coverage_fraction=0.0,
        # nonlinear charging
        cs_profiles=cs_profiles,           # {cs_type: [(E, T(E)), ...]}
        station_type=station_type,         # {Sxxx: cs_type}
        pl_time_between=_pl_time_between,  # callable
        # passthroughs
        xml_departure_node_id=dep_node,
        xml_arrival_node_id=arr_node,
    )
    return parameters

# ---------------- Schneider TXT loader (kept as-is) --------------------- #

def get_parameters(file: string, num: int = 0, wireless_coverage: str = "none") -> Dict[string, Any]:
    """
    Extract parameters from Schneider-style TXT instance files with optional wireless heuristics.
    """
    df = pd.read_csv(file, sep=r'\s+')
    df_filtered = df.iloc[:-5]
    original_data = df_filtered.to_numpy()

    depot_copy = original_data[0].copy()
    depot_copy[0] = "D0_end"

    with open(file, 'r') as fh:
        lines = fh.readlines()
        for line in lines:
            if line.startswith('Q Vehicle fuel tank capacity'):
                Q = float(line.split('/')[1])
            elif line.startswith('C Vehicle load capacity'):
                C = float(line.split('/')[1])
            elif line.startswith('g inverse refueling rate'):
                g = float(line.split('/')[1])
            elif line.startswith('r fuel consumption rate'):
                h = float(line.split('/')[1])
            elif line.startswith('v average Velocity'):
                v = float(line.split('/')[1])

    final_station_index = np.sum(df_filtered["Type"] == 'f')
    stations_copy = original_data[1:final_station_index + 1].copy()
    original_stations = [str(row[0]) for _, row in enumerate(stations_copy)]

    replicate_stations = np.tile(stations_copy, (num, 1))
    for count, value in enumerate(replicate_stations):
        value[0] = "S_dummy" + str(count)

    final_data = np.vstack((original_data, depot_copy, replicate_stations))

    clients = [str(row[0]) for _, row in enumerate(final_data) if str(row[1]) == "c"]
    stations = [str(row[0]) for _, row in enumerate(final_data) if str(row[1]) == "f"]
    all_nodes = [str(row[0]) for _, row in enumerate(final_data)]
    depot_start = ["D0"]
    depot_end   = ["D0_end"]

    locations, demand, ready_time, due_date, service_time = {}, {}, {}, {}, {}
    arcs, times = {}, {}
    for row in final_data:
        name = str(row[0])
        locations[name]    = (float(row[2]), float(row[3]))
        demand[name]       = float(row[4])
        ready_time[name]   = float(row[5])
        due_date[name]     = float(row[6])
        service_time[name] = float(row[7])

    for i, (xi, yi) in locations.items():
        for j, (xj, yj) in locations.items():
            d = math.hypot(xi - xj, yi - yj)
            arcs[(i, j)]  = d
            times[(i, j)] = d / v

    if wireless_coverage not in {"none", "light", "moderate", "high"}:
        wireless_coverage = "none"
    cov_map = {"none": 0.0, "light": 0.2, "moderate": 0.4, "high": 0.6}
    coverage_fraction = cov_map[wireless_coverage]
    w_charge_rate = 0.9

    wireless_coverage_dict = {}
    wireless_charge = {}
    net_energy_consumption = {}
    for i in all_nodes:
        for j in all_nodes:
            wireless_coverage_dict[(i, j)] = coverage_fraction
            wireless_charge[(i, j)] = w_charge_rate * arcs[(i, j)] * coverage_fraction
            net_energy_consumption[(i, j)] = h * arcs[(i, j)] - wireless_charge[(i, j)]

    travel_time_series = [due_date[c] - ready_time[c] for c in clients] if clients else [1.0]
    std_val  = statistics.stdev(travel_time_series) if len(travel_time_series) > 1 else 1.0
    mean_val = statistics.mean(travel_time_series)

    parameters = dict(
        Q=Q, C=C, g=g, h=h, v=v,
        clients=clients, stations=stations, all_nodes=all_nodes,
        depot_start=depot_start, depot_end=depot_end,
        demand=demand, ready_time=ready_time, due_date=due_date, service_time=service_time,
        arcs=arcs, times=times, final_data=final_data, original_stations=original_stations,
        locations=locations, std=std_val, mean=mean_val,
        time_series=travel_time_series, normal_times=times.copy(),
        w_charge_rate=w_charge_rate,
        wireless_coverage=wireless_coverage_dict,
        wireless_charge=wireless_charge,
        net_energy_consumption=net_energy_consumption,
        coverage_level=wireless_coverage,
        coverage_fraction=coverage_fraction
    )
    return parameters
