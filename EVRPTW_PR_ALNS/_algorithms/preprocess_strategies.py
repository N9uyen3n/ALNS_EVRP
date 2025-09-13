# preprocess_strategies.py
from math import inf

class FRVCPPreprocessor:
    """
    Montoya Appendix A.1/A.2 filters (Strategies 1–4).
    Cheap O(1) checks you can call before trying any CS insertion.
    """
    def __init__(self, parameters, checker):
        self.p = parameters
        self.checker = checker  # MIPCheck instance (already in your code)
        # Graph bits
        self.I = set(self.p["clients"])
        self.F = set(self.p["original_stations"])
        self.D0 = self.p["depot_start"][0] if isinstance(self.p["depot_start"], list) else self.p["depot_start"]
        self.D0_end = self.p["depot_end"][0] if isinstance(self.p["depot_end"], list) else self.p["depot_end"]
        # Travel-time matrix can be "normal_times" or "times" depending on where you call
        self.t = self.p.get("normal_times", self.p.get("times"))
        self.e = checker.get_energy_consumption    # function (i,j) -> energy
        self.Q = self.p["Q"]
        self.p_i = self.p["service_time"]
        self.Tmax = self.p.get("max_travel_time", float("inf"))

        # Piecewise charging profiles to compute fastest rate rho^0_j (max slope da/dc)
        self.cs_profiles = self.p.get("cs_profiles", {})
        self.station_type = self.p.get("station_type", {})
        self.g = self.p["g"]  # inverse charging rate (time per energy) fallback

        # Precompute fastest charging rate for each station
        self._rho0 = {}
        for j in self.F:
            stype = self.station_type.get(j, "fast").lower()
            prof = self.cs_profiles.get(stype)
            if prof and len(prof) >= 2:
                # prof points are (a_k, c_k) = (energy level, time)
                # rho^0 = max_k (Δa/Δc)
                slopes = []
                for k in range(len(prof) - 1):
                    da = prof[k+1][0] - prof[k][0]
                    dc = prof[k+1][1] - prof[k][1]
                    if dc > 0:
                        slopes.append(da / dc)
                self._rho0[j] = max(slopes) if slopes else (1.0 / self.g)
            else:
                # Fallback to linear: rate = 1/g (energy per time)
                self._rho0[j] = 1.0 / self.g

        # Precompute closest depot/CS in energy to each customer, for both directions
        self._c_in = {}   # argmin_l e_{l,i}, l in F ∪ {D0}
        self._emin_in = {}  # value
        self._c_out = {}  # argmin_l e_{i,l}, l in F ∪ {D0_end}
        self._emin_out = {}
        nodes_in = list(self.F | {self.D0})
        nodes_out = list(self.F | {self.D0_end})
        for i in self.I:
            # incoming
            best_l, best_val = None, inf
            for l in nodes_in:
                try:
                    val = self.e(l, i)
                    if val < best_val:
                        best_l, best_val = l, val
                except KeyError:
                    continue
            self._c_in[i], self._emin_in[i] = best_l, best_val if best_l else 0.0
            # outgoing
            best_l2, best_val2 = None, inf
            for l in nodes_out:
                try:
                    val2 = self.e(i, l)
                    if val2 < best_val2:
                        best_l2, best_val2 = l, val2
                except KeyError:
                    continue
            self._c_out[i], self._emin_out[i] = best_l2, best_val2 if best_l2 else 0.0

        # Optional: Global ban list (Strategy 1) for MILP-style preprocessing
        self._ban_between = set()
        if self.Tmax < float("inf"):
            for i in self.I:
                for h in self.I:
                    if i == h: 
                        continue
                    for j in self.F:
                        try:
                            # u = t_{i,j}+t_{j,h}-t_{i,h}
                            u = self.t[i, j] + self.t[j, h] - self.t[i, h]
                            ec = self.e(i, j) + self.e(j, h) - self.e(i, h)
                            v = (ec / self.rho0(j)) if ec > 0 else 0.0
                            # base "skeleton" time for a 2-customer route i->h
                            base_ts_pair = (self.t[self.D0, i] + self.p_i.get(i, 0) + 
                                          self.t[i, h] + self.p_i.get(h, 0) + 
                                          self.t[h, self.D0_end])
                            if base_ts_pair + (u + v) > self.Tmax:
                                self._ban_between.add((i, j, h))
                        except KeyError:
                            continue

    def rho0(self, j):  # fastest charging rate at station j (energy per unit time)
        return self._rho0.get(j, 1.0 / self.g)

    # ---------- Strategy 2: forbid j after i if battery can't even reach j ----------
    def allow_after(self, i, j):
        """Strategy 2: Check if it's possible to visit station j after customer i"""
        if i not in self.I or j not in self.F:
            return True  # Allow non-customer/non-station combinations
        try:
            # Q - e_{c(i),i} is LB on arrival energy at i (best case: come from closest fully charged)
            # If that LB is < e_{i,j}, then i->j is impossible
            return (self.Q - self.min_in.get(i, 0)) >= self.e(i, j)
        except KeyError:
            return True  # Allow if data missing

    def allow_before(self, j, i):
        """Strategy 3: Check if it's possible to visit station j before customer i"""
        if j not in self.F or i not in self.I:
            return True  # Allow non-station/non-customer combinations
        try:
            # Q - e_{j,i} is LB on energy when arriving to i from j with full battery at j
            # Must be enough to at least reach closest depot/CS from i
            return (self.Q - self.e(j, i)) >= self.min_out.get(i, 0)
        except KeyError:
            return True  # Allow if data missing

    # ---------- Strategy 1/4 fast time LB for inserting j between (i,h) ----------
    def delta_time_lb_between(self, i, j, h):
        """
        Lower bound on the (detour travel + charging) time if we insert station j between i and h.
        u = t_{i,j} + t_{j,h} - t_{i,h}
        v = max(0, e_{i,j} + e_{j,h} - e_{i,h}) / rho0_j
        Returns u + v  (no service times here; add to route's current travel+service).
        """
        try:
            u = self.t[i, j] + self.t[j, h] - self.t[i, h]
            ec = self.e(i, j) + self.e(j, h) - self.e(i, h)
            v = (ec / self.rho0(j)) if ec > 0 else 0.0
            return u + v
        except KeyError:
            return 0.0  # Return 0 if data missing

    def passes_all_between(self, base_travel_plus_service, i, j, h):
        """Composite check = S2(i->j) & S3(j->h) & S1/4 time bound vs Tmax."""
        # Check global ban list first (Strategy 1)
        if (i, j, h) in self._ban_between:
            return False
        
        # Strategy 2: Can we reach j from i?
        if not self.allow_after(i, j):
            return False
        
        # Strategy 3: Can we continue from j to h?
        if not self.allow_before(j, h):
            return False
        
        # Strategy 4: Time bound check
        if self.Tmax < inf:
            delta_time = self.delta_time_lb_between(i, j, h)
            if base_travel_plus_service + delta_time > self.Tmax:
                return False
        
        return True

    def is_valid_insertion(self, prev_node, station, next_node):
        """Simple wrapper for single insertion checks"""
        # Skip depot nodes
        depot_nodes = {self.D0, self.D0_end}
        if prev_node in depot_nodes or next_node in depot_nodes:
            return True
        
        # Only apply filters if both nodes are customers and station is in original stations
        if prev_node in self.I and next_node in self.I and station in self.F:
            # For individual insertion, we use a simple time estimate
            try:
                # Estimate base time for a simple 2-customer route
                base_time = (self.t.get((self.D0, prev_node), 0) + 
                           self.p_i.get(prev_node, 0) +
                           self.t.get((prev_node, next_node), 0) + 
                           self.p_i.get(next_node, 0) +
                           self.t.get((next_node, self.D0_end), 0))
                return self.passes_all_between(base_time, prev_node, station, next_node)
            except:
                return True  # Allow if estimation fails
        
        return True  # Allow by default for non-customer combinations