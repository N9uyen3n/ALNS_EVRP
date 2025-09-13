import numpy as np
import random


class MIPCheck:
    def __init__(self, parameters):
        
        self.parameters = parameters
        self.clients = self.parameters["clients"]
        self.stations = self.parameters["stations"]
        self.all_nodes = self.parameters["all_nodes"]
        self.depot_start = self.parameters["depot_start"]
        self.depot_end = self.parameters["depot_end"]
        self.demand = self.parameters["demand"]
        self.ready_time = self.parameters["ready_time"]
        self.due_date = self.parameters["due_date"]
        self.service_time = self.parameters["service_time"]
        self.arcs = self.parameters["arcs"]
        self.times = self.parameters["normal_times"]
        self.C = self.parameters["C"]
        self.Q = self.parameters["Q"]
        self.g = self.parameters["g"]  # This is INVERSE refueling rate
        self.h = self.parameters["h"]
        self.v = self.parameters["v"]
        self.std = self.parameters["std"]
        self.mean = self.parameters["mean"]
        
        # NEW: Duration & objective function parameters
        self.Tmax = self.parameters.get("max_travel_time", float("inf"))
        self.stations_set = set(self.parameters.get("stations", []))
        
        # NEW: PL charging objects from parameters
        self.cs_profiles = self.parameters.get("cs_profiles", {})
        self.station_type = self.parameters.get("station_type", {})
        self.pl_time_between = self.parameters.get("pl_time_between")
        
        # Convert to sets for O(1) lookup
        self.clients_set = set(self.clients)
        
        # SPEEDUP: Add route breakdown cache
        self._rb_cache = {}
        
        # FIXED: Use standard energy consumption when wireless coverage is "none"
        if self.parameters.get("coverage_level") == "none" or self.parameters.get("coverage_fraction", 0.0) == 0.0:
            # No wireless charging - use standard h * distance
            self.energy_consumption = {}
            for (i, j), distance in self.arcs.items():
                self.energy_consumption[(i, j)] = self.h * distance
        else:
            # Use net energy consumption (with wireless)
            self.energy_consumption = self.parameters.get("net_energy_consumption", {})
            if not self.energy_consumption:
                for (i, j), distance in self.arcs.items():
                    self.energy_consumption[(i, j)] = self.h * distance

    def invalidate_cache_for_route(self, route):
        """SPEEDUP: Invalidate cache entry for a specific route"""
        key = tuple(route)
        self._rb_cache.pop(key, None)

    def clear_cache(self):
        """SPEEDUP: Clear entire cache if needed"""
        self._rb_cache.clear()

    def _pl_charge_time_at(self, station_name, e_from, e_to):
        """Time at a station to go from e_from to e_to using its profile."""
        if e_to <= e_from:
            return 0.0
        stype = self.station_type.get(station_name, "fast").lower()
        prof = self.cs_profiles.get(stype, [(0.0, 0.0), (self.Q, self.Q * self.g)])  # fallback to linear
        return self.pl_time_between(prof, e_from, e_to) if self.pl_time_between else (e_to - e_from) * self.g

    def calculate_optimal_recharge_amount(self, current_energy, energy_required):
        """
        FIXED: Add tiny helper calculate_optimal_recharge_amount (Yi proxy)
        Calculate the optimal recharge amount needed at a station
        
        Args:
            current_energy: Current energy level
            energy_required: Energy required to complete the route
            
        Returns:
            Optimal recharge amount (0 if no recharge needed)
        """
        if current_energy >= energy_required:
            return 0.0
        
        recharge_amount = energy_required - current_energy
        recharge_amount = min(recharge_amount, self.Q - current_energy)  # Can't exceed tank capacity
        return max(0.0, recharge_amount)

    def update_times(self, p, n):
        """Update travel times with stochastic variation - DON'T USE FOR PAPER COMPARISON"""
        new_times = self.parameters["times"].copy()
        for i in self.all_nodes:
            for j in self.all_nodes:
                if i != j:
                    if random.random() < p:
                        stochastic = np.random.normal(0, n*self.std, 1)[0]
                        if new_times[i,j] + stochastic > 0:
                            new_times[i,j] = new_times[i,j] + stochastic
        self.times = new_times
        # SPEEDUP: Clear cache when times change
        self.clear_cache()

    def get_energy_consumption(self, node_i, node_j):
        """Get energy consumption for arc (i,j)"""
        return self.energy_consumption[(node_i, node_j)]

    def calculate_required_energy_at_station(self, route, station_index):
        """
        FIXED: Calculate energy required at station to reach next station/depot
        Removed 5% safety margin for paper comparison
        """
        total_energy_needed = 0.0
        
        for i in range(station_index + 1, len(route)):
            prev_node = route[i - 1]
            curr_node = route[i]
            
            energy_needed = self.get_energy_consumption(prev_node, curr_node)
            total_energy_needed += energy_needed
            
            # Stop if we reach next station or depot_end
            if curr_node in self.stations_set or curr_node in self.depot_end:
                break
        
        # FIXED: No safety margin for paper comparison (was 1.05)
        return total_energy_needed

    def route_breakdown(self, route):
        """
        SPEEDUP: Cached version of route simulation
        NEW: Simulate a route with PL charging.
        Returns dict with times: travel, charge, service, waiting, duration; and 'feasible' flag.
        Feasibility includes energy >= 0, time windows, and route_duration <= Tmax.
        """
        # SPEEDUP: Check cache first
        key = tuple(route)
        cached_result = self._rb_cache.get(key)
        if cached_result is not None:
            return cached_result
        
        INF = 1e18
        if len(route) < 2:
            result = dict(travel=0.0, charge=0.0, service=0.0, waiting=0.0, duration=0.0, feasible=True)
            self._rb_cache[key] = result
            return result

        t_travel = t_charge = t_service = t_wait = 0.0
        e = self.Q
        t = self.ready_time.get(route[0], 0.0)

        # wait at start if needed
        if t < self.ready_time.get(route[0], 0.0):
            t_wait += (self.ready_time[route[0]] - t)
            t = self.ready_time[route[0]]

        try:
            for i in range(len(route) - 1):
                node, nxt = route[i], route[i+1]

                # Service or charge at node
                if node in self.stations_set:
                    # "just enough to reach next stop" target
                    required = self.calculate_required_energy_at_station(route, i)
                    if required > e + 1e-9:
                        t_inc = self._pl_charge_time_at(node, e, min(self.Q, required))
                        t_charge += t_inc
                        t += t_inc
                        e = min(self.Q, required)
                else:
                    st = self.service_time.get(node, 0.0)
                    t_service += st
                    t += st

                # Travel to nxt
                tt = self.times[(node, nxt)]
                need = self.get_energy_consumption(node, nxt)
                t_travel += tt
                t += tt
                e -= need
                if e < -1e-9:
                    result = dict(travel=t_travel, charge=t_charge, service=t_service, waiting=t_wait,
                                duration=INF, feasible=False)
                    self._rb_cache[key] = result
                    return result

                # Time-window at nxt
                due, ready = self.due_date.get(nxt, 1e18), self.ready_time.get(nxt, 0.0)
                if t > due + 1e-9:
                    result = dict(travel=t_travel, charge=t_charge, service=t_service, waiting=t_wait,
                                duration=INF, feasible=False)
                    self._rb_cache[key] = result
                    return result
                if t < ready:
                    t_wait += (ready - t)
                    t = ready

            duration = t_travel + t_charge + t_service + t_wait
            feasible = (duration <= self.Tmax + 1e-9)  # hard cap
            result = dict(travel=t_travel, charge=t_charge, service=t_service, waiting=t_wait,
                        duration=duration, feasible=feasible)
            self._rb_cache[key] = result
            return result
        except Exception:
            result = dict(travel=0.0, charge=0.0, service=0.0, waiting=0.0,
                        duration=INF, feasible=False)
            self._rb_cache[key] = result
            return result

    # NEW: Thin wrappers used by the rest of the code
    def route_feasible(self, route) -> bool:
        """Check if route is feasible (including Tmax constraint)"""
        return self.route_breakdown(route)["feasible"]

    def route_duration(self, route) -> float:
        """Get total duration of route"""
        return self.route_breakdown(route)["duration"]

    def route_objective_time(self, route) -> float:
        """Get objective time for route (travel + charging, exclude service & waiting)"""
        b = self.route_breakdown(route)
        # Montoya objective = travel + charging (exclude service & waiting)
        return b["travel"] + b["charge"]

    # Backwards compatibility for old calls
    def time_energy(self, route) -> bool:
        """Legacy method - now delegates to route_feasible"""
        return self.route_feasible(route)

    def route_total_time(self, route) -> float:
        """Legacy method - now delegates to route_duration"""
        return self.route_duration(route)

    def time(self, route) -> bool:
        """Time-only check"""
        if len(route) < 2:
            return True
        
        try:
            current_time = self.ready_time[route[0]]
            current_energy = self.Q
            
            for i in range(len(route) - 1):
                current_node = route[i]
                next_node = route[i + 1]
                
                if current_node in self.stations_set:
                    if i > 0:
                        energy_required = self.calculate_required_energy_at_station(route, i)
                        
                        # FIXED: Replace inline recharge lines with call to helper
                        recharge_amount = self.calculate_optimal_recharge_amount(current_energy, energy_required)
                        
                        if recharge_amount > 0:
                            if self.pl_time_between:  # Use PL if available
                                recharge_time = self._pl_charge_time_at(current_node, current_energy, current_energy + recharge_amount)
                            else:  # Fallback to linear
                                recharge_time = recharge_amount * self.g
                            current_time += recharge_time
                            current_energy += recharge_amount
                else:
                    current_time += self.service_time.get(current_node, 0)
                
                travel_time = self.times[(current_node, next_node)]
                current_time += travel_time
                current_energy -= self.get_energy_consumption(current_node, next_node)
                
                if current_time > self.due_date[next_node] + 1e-6:
                    return False
                
                if current_time < self.ready_time[next_node]:
                    current_time = self.ready_time[next_node]
            
            return True
            
        except (KeyError, ValueError, ZeroDivisionError):
            return False

    def energy(self, route) -> bool:
        """Energy-only check"""
        if len(route) < 2:
            return True
        
        try:
            current_energy = self.Q
            
            for i in range(len(route) - 1):
                current_node = route[i]
                next_node = route[i + 1]
                
                if current_node in self.stations_set and i > 0:
                    energy_required = self.calculate_required_energy_at_station(route, i)
                    
                    # FIXED: Replace inline recharge lines with call to helper
                    recharge_amount = self.calculate_optimal_recharge_amount(current_energy, energy_required)
                    current_energy += recharge_amount
                
                energy_consumption = self.get_energy_consumption(current_node, next_node)
                current_energy -= energy_consumption
                
                if current_energy < -1e-6:
                    return False
            
            return True
            
        except (KeyError, ValueError):
            return False

    def time_extractor(self, route):
        """Extract arrival times"""
        if len(route) < 2:
            return [self.ready_time.get(route[0], 0)] if route else []
        
        try:
            times = []
            current_time = self.ready_time[route[0]]
            current_energy = self.Q
            times.append(current_time)
            
            for i in range(len(route) - 1):
                current_node = route[i]
                next_node = route[i + 1]
                
                if current_node in self.stations_set and i > 0:
                    energy_required = self.calculate_required_energy_at_station(route, i)
                    
                    # FIXED: Replace inline recharge lines with call to helper
                    recharge_amount = self.calculate_optimal_recharge_amount(current_energy, energy_required)
                    
                    if recharge_amount > 0:
                        if self.pl_time_between:  # Use PL if available
                            recharge_time = self._pl_charge_time_at(current_node, current_energy, current_energy + recharge_amount)
                        else:  # Fallback to linear
                            recharge_time = recharge_amount * self.g
                        current_time += recharge_time
                        current_energy += recharge_amount
                else:
                    current_time += self.service_time.get(current_node, 0)
                
                travel_time = self.times[(current_node, next_node)]
                current_time += travel_time
                current_energy -= self.get_energy_consumption(current_node, next_node)
                
                current_time = max(current_time, self.ready_time[next_node])
                times.append(current_time)
            
            return times
            
        except (KeyError, ValueError, ZeroDivisionError):
            raise Exception("This route is not feasible")

    def energy_extractor(self, route):
        """Extract arrival energy levels"""
        if len(route) < 2:
            return [self.Q] if route else []
        
        try:
            energies = []
            current_energy = self.Q
            energies.append(current_energy)
            
            for i in range(len(route) - 1):
                current_node = route[i]
                next_node = route[i + 1]
                
                if current_node in self.stations_set and i > 0:
                    energy_required = self.calculate_required_energy_at_station(route, i)
                    
                    # FIXED: Replace inline recharge lines with call to helper
                    recharge_amount = self.calculate_optimal_recharge_amount(current_energy, energy_required)
                    current_energy += recharge_amount
                
                energy_consumption = self.get_energy_consumption(current_node, next_node)
                current_energy -= energy_consumption
                energies.append(current_energy)
            
            return energies
            
        except (KeyError, ValueError):
            raise Exception("This route is not feasible")

    def energy_extractor_departure(self, route):
        """Extract departure energy levels"""
        if len(route) < 2:
            return [self.Q] if route else []
        
        try:
            departure_energies = []
            current_energy = self.Q
            
            for i in range(len(route)):
                current_node = route[i]
                
                if current_node in self.stations_set and i > 0:
                    energy_required = self.calculate_required_energy_at_station(route, i)
                    
                    # FIXED: Replace inline recharge lines with call to helper
                    recharge_amount = self.calculate_optimal_recharge_amount(current_energy, energy_required)
                    current_energy += recharge_amount
                
                departure_energies.append(current_energy)
                
                if i < len(route) - 1:
                    next_node = route[i + 1]
                    energy_consumption = self.get_energy_consumption(current_node, next_node)
                    current_energy -= energy_consumption
            
            return departure_energies
            
        except (KeyError, ValueError):
            raise Exception("This route is not feasible")