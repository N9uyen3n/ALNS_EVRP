# preprocess_strategies.py
from math import inf

class FRVCPPreprocessor:
    """
    Montoya Appendix A.1/A.2 filters (Strategies 1–4) with paper-aligned enhancements.
    """
    def __init__(self, parameters, checker):
        self.p = parameters
        self.checker = checker  # MIPCheck instance
        # Graph bits
        self.I = set(self.p["clients"])
        self.F = set(self.p["original_stations"])
        self.D0 = self.p["depot_start"][0] if isinstance(self.p["depot_start"], list) else self.p["depot_start"]
        self.D0_end = self.p["depot_end"][0] if isinstance(self.p["depot_end"], list) else self.p["depot_end"]
        # Travel-time matrix
        self.t = self.p.get("normal_times", self.p.get("times"))
        self.e = checker.get_energy_consumption    # function (i,j) -> energy
        self.Q = self.p["Q"]
        self.p_i = self.p["service_time"]
        self.Tmax = self.p.get("max_travel_time", float("inf"))

        # PAPER-ALIGNED: Precompute fastest PWL slope rho^max_j (not average)
        self.cs_profiles = self.p.get("cs_profiles", {})
        self.station_type = self.p.get("station_type", {})
        self.g = self.p["g"]  # inverse charging rate fallback

        # Enhanced: Fastest charging rate computation using MAX slope
        self._rho_max = {}
        for j in self.F:
            stype = self.station_type.get(j, "fast").lower()
            prof = self.cs_profiles.get(stype)
            if prof and len(prof) >= 2:
                # PAPER-ALIGNED: rho^max = MAX slope (not average)
                slopes = []
                for k in range(len(prof) - 1):
                    da = prof[k+1][0] - prof[k][0]
                    dc = prof[k+1][1] - prof[k][1]
                    if dc > 0:
                        slopes.append(da / dc)
                self._rho_max[j] = max(slopes) if slopes else (1.0 / self.g)
            else:
                # Fallback to linear: rate = 1/g (energy per time)
                self._rho_max[j] = 1.0 / self.g

        # PAPER-ALIGNED: Precompute closest depot/CS tables for S2/S3 (cached for speed)
        self.closest_in = {}   # argmin_l e_{l,i}, l in F ∪ {D0}
        self.closest_out = {}  # argmin_l e_{i,l}, l in F ∪ {D0_end}
        self.min_in = {}       # min energy TO each customer
        self.min_out = {}      # min energy FROM each customer
        
        nodes_in = list(self.F | {self.D0})
        nodes_out = list(self.F | {self.D0_end})
        
        for i in self.I:
            # incoming - find closest station/depot TO customer i
            try:
                self.closest_in[i] = min(nodes_in, key=lambda l: self.e(l, i))
                self.min_in[i] = self.e(self.closest_in[i], i)
            except (KeyError, ValueError):
                self.closest_in[i] = self.D0
                self.min_in[i] = 0.0
                
            # outgoing - find closest station/depot FROM customer i  
            try:
                self.closest_out[i] = min(nodes_out, key=lambda l: self.e(i, l))
                self.min_out[i] = self.e(i, self.closest_out[i])
            except (KeyError, ValueError):
                self.closest_out[i] = self.D0_end
                self.min_out[i] = 0.0

        # PAPER-ALIGNED: Global ban list with size threshold (optional S1)
        self._ban_between = set()
        instance_size = len(self.I) * len(self.I) * len(self.F)
        if self.Tmax < float("inf") and instance_size < 50000:  # Size threshold
            for i in self.I:
                for h in self.I:
                    if i == h: 
                        continue
                    for j in self.F:
                        try:
                            # PAPER-ALIGNED: Use rho^max for S1 bound
                            u = self.t[i, j] + self.t[j, h] - self.t[i, h]
                            ec = self.e(i, j) + self.e(j, h) - self.e(i, h)
                            v = (ec / self.rho_max(j)) if ec > 0 else 0.0
                            # Two-customer skeleton time
                            base_ts_pair = (self.t[self.D0, i] + self.p_i.get(i, 0) + 
                                          self.t[i, h] + self.p_i.get(h, 0) + 
                                          self.t[h, self.D0_end])
                            if base_ts_pair + (u + v) > self.Tmax:
                                self._ban_between.add((i, j, h))
                        except KeyError:
                            continue

        # PAPER-ALIGNED: Memoization for rank_stations_by_lb
        self._rank_cache = {}

    def rho_max(self, j):  
        """PAPER-ALIGNED: Fastest charging rate at station j (MAX PWL slope)"""
        return self._rho_max.get(j, 1.0 / self.g)

    # ---------- Strategy 2: forbid j after i if battery can't even reach j ----------
    def allow_after(self, i, j):
        """Strategy 2: Check if it's possible to visit station j after customer i"""
        if i not in self.I or j not in self.F:
            return True  # Allow non-customer/non-station combinations
        try:
            # PAPER-ALIGNED: Q - min_l e_{l,i} >= e_{i,j}
            return (self.Q - self.min_in.get(i, 0)) >= self.e(i, j)
        except KeyError:
            return True  # Allow if data missing

    def allow_before(self, j, i):
        """Strategy 3: Check if it's possible to visit station j before customer i"""
        if j not in self.F or i not in self.I:
            return True  # Allow non-station/non-customer combinations
        try:
            # PAPER-ALIGNED: Q - e_{j,i} >= min_l e_{i,l}
            return (self.Q - self.e(j, i)) >= self.min_out.get(i, 0)
        except KeyError:
            return True  # Allow if data missing

    # ---------- PAPER-ALIGNED S4 with fastest PWL slope ----------
    def delta_time_lb_between(self, i, j, h):
        """
        PAPER-ALIGNED S4: u + v where v uses rho^max_j (fastest PWL slope)
        """
        try:
            u = self.t[i, j] + self.t[j, h] - self.t[i, h]
            ec = self.e(i, j) + self.e(j, h) - self.e(i, h)
            v = (ec / self.rho_max(j)) if ec > 0 else 0.0  # Use rho^max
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
        
        # Strategy 4: Time bound check with rho^max
        if self.Tmax < inf:
            delta_time = self.delta_time_lb_between(i, j, h)
            if base_travel_plus_service + delta_time > self.Tmax:
                return False
        
        return True

    def rank_stations_by_lb(self, i, h, k=3):
        """
        PAPER-ALIGNED: Rank stations by S4 lower bound u+v (not distance).
        Returns top-K stations sorted by time lower bound.
        """
        cache_key = (i, h, k)
        if cache_key in self._rank_cache:
            return self._rank_cache[cache_key]
            
        if i not in self.I or h not in self.I:
            result = list(self.F)[:k]  # Return first k if not customer-customer arc
            self._rank_cache[cache_key] = result
            return result
        
        station_bounds = []
        for j in self.F:
            # Quick S2/S3 filter first
            if not (self.allow_after(i, j) and self.allow_before(j, h)):
                continue
            
            try:
                # PAPER-ALIGNED: Use S4 lower bound u+v with rho^max
                lower_bound = self.delta_time_lb_between(i, j, h)
                station_bounds.append((j, lower_bound))
            except KeyError:
                continue
        
        # Sort by S4 lower bound and return top-K stations
        station_bounds.sort(key=lambda x: x[1])
        result = [station for station, bound in station_bounds[:k]]
        self._rank_cache[cache_key] = result
        return result

    def is_valid_insertion(self, prev_node, station, next_node):
        """Simple wrapper for single insertion checks with symmetry rules"""
        # Skip depot nodes
        depot_nodes = {self.D0, self.D0_end}
        if prev_node in depot_nodes or next_node in depot_nodes:
            return True
        
        # PAPER-ALIGNED: Symmetry rule - forbid consecutive stations
        if prev_node in self.F or next_node in self.F:
            return False
        
        # Only apply filters if both nodes are customers and station is valid
        if prev_node in self.I and next_node in self.I and station in self.F:
            try:
                # Simple time estimate for individual insertion
                base_time = (self.t.get((self.D0, prev_node), 0) + 
                           self.p_i.get(prev_node, 0) +
                           self.t.get((prev_node, next_node), 0) + 
                           self.p_i.get(next_node, 0) +
                           self.t.get((next_node, self.D0_end), 0))
                return self.passes_all_between(base_time, prev_node, station, next_node)
            except:
                return True  # Allow if estimation fails
        
        return True  # Allow by default for non-customer combinations