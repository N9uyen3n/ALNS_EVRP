from EVRPTW_PR_ALNS.mip_check import MIPCheck
from EVRPTW_PR_ALNS.helper_function import Helper
from math import ceil
from random import uniform, sample


class StationRemoval():
    def __init__(self, parameters):
        """
        This is a constructor to create a station removal object
        :param parameters: parameters got from a file reader from an instance
        """
        self.parameters = parameters
        self.checker = MIPCheck(self.parameters)
        self.helper = Helper(self.parameters)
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
        self.times = self.parameters["times"]
        self.final_data = self.parameters["final_data"]
        self.original_stations = self.parameters["original_stations"]
        self.Q = self.parameters["Q"]
        self.C = self.parameters["C"]
        self.g = self.parameters["g"]
        self.h = self.parameters["h"]
        self.v = self.parameters["v"]
        
        # OPTIMIZED: Much tighter station removal ranges to reduce repair overhead
        num_customers = len(self.clients)
        if num_customers >= 80:
            self.lower = 0.03  # Very aggressive for large instances
            self.upper = 0.12
        elif num_customers >= 50:
            self.lower = 0.04
            self.upper = 0.15
        else:
            self.lower = 0.05
            self.upper = 0.20
        
        # Convert to sets for O(1) lookup
        self.original_stations_set = set(self.original_stations)

    def _remove_stations_ultra_fast(self, routes, removal_stations):
        """
        OPTIMIZED: Ultra-fast station removal using set operations and list comprehensions
        """
        removal_positions = set(removal_stations)
        new_routes = []
        
        for i, route in enumerate(routes):
            if not route:
                new_routes.append([])
                continue
            
            # Build set of positions to remove for this route
            positions_to_remove = {j for (route_idx, j) in removal_positions if route_idx == i}
            
            # Build new route excluding removed positions
            new_route = [route[j] for j in range(len(route)) if j not in positions_to_remove]
            new_routes.append(new_route)
            
        return new_routes

    def random_removal(self, routes):
        """
        OPTIMIZED: Smart random removal with distance-weighted bias for better repair success
        """
        # Count stations
        counter_stations = 0
        station_positions = []  # (route_idx, position, station_node)
        
        for i, route in enumerate(routes):
            for j, node in enumerate(route):
                if node in self.original_stations_set:
                    counter_stations += 1
                    station_positions.append((i, j, node))

        if counter_stations == 0:
            return routes

        # Calculate removal bounds
        removal_lower = max(1, int(min(self.lower * counter_stations, 20)))
        removal_upper = max(1, int(min(self.upper * counter_stations, 40)))
        sigma = ceil(uniform(removal_lower, removal_upper))

        if len(station_positions) == 0:
            return routes

        # OPTIMIZED: Distance-weighted selection (60% bias towards problematic stations)
        distance_weighted_stations = []
        
        for route_idx, pos, station in station_positions:
            if pos > 0 and pos < len(routes[route_idx]) - 1:  # Avoid depot boundaries
                route = routes[route_idx]
                distance = (self.arcs[route[pos-1], route[pos]] +
                           self.arcs[route[pos], route[pos+1]])
                distance_weighted_stations.append(((route_idx, pos), distance))
        
        if not distance_weighted_stations:
            # Fallback to pure random if no valid stations
            removal_stations = [(route_idx, pos) for route_idx, pos, _ in station_positions[:sigma]]
        else:
            # Sort by distance (descending) and use biased selection
            distance_weighted_stations.sort(key=lambda x: x[1], reverse=True)
            
            bias_count = min(int(0.6 * sigma), len(distance_weighted_stations))
            random_count = min(sigma - bias_count, len(distance_weighted_stations) - bias_count)
            
            # Select from worst-distance stations
            biased_selection = [item[0] for item in distance_weighted_stations[:bias_count]]
            
            # Add random selection from remaining
            remaining = [item[0] for item in distance_weighted_stations[bias_count:]]
            if remaining and random_count > 0:
                random_selection = sample(remaining, min(random_count, len(remaining)))
                biased_selection.extend(random_selection)
            
            removal_stations = biased_selection[:sigma]

        return self._remove_stations_ultra_fast(routes, removal_stations)

    def worst_distance_removal(self, routes):
        """
        OPTIMIZED: Ultra-fast worst distance removal
        """
        counter_stations = 0
        distance_stations = {}
        
        for i, route in enumerate(routes):
            for j in range(1, len(route) - 1):  # Avoid depot indices
                if route[j] in self.original_stations_set:
                    counter_stations += 1
                    distance_stations[(i, j)] = (self.arcs[route[j-1], route[j]] +
                                                self.arcs[route[j], route[j+1]])

        if counter_stations == 0:
            return routes

        # Calculate removal bounds
        removal_lower = max(1, int(min(self.lower * counter_stations, 20)))
        removal_upper = max(1, int(min(self.upper * counter_stations, 40)))
        sigma = ceil(uniform(removal_lower, removal_upper))

        if not distance_stations:
            return routes

        # Sort by distance (descending) and take top sigma
        sorted_stations = sorted(distance_stations, key=distance_stations.get, reverse=True)
        sigma = min(sigma, len(sorted_stations))
        removal_stations = sorted_stations[:sigma]

        return self._remove_stations_ultra_fast(routes, removal_stations)

    def worst_charge_removal(self, routes):
        """
        OPTIMIZED: Fast worst charge removal with limited route processing
        Remove stations where EVs arrive with high battery levels (inefficient use)
        """
        counter_stations = 0
        energy_cost = {}
        
        # OPTIMIZED: Process only first 10 routes for speed on large instances
        routes_to_process = routes[:10] if len(routes) > 10 else routes
        
        for i, route in enumerate(routes_to_process):
            for node in route:
                if node in self.original_stations_set:
                    counter_stations += 1
            
            # Only calculate energy for routes that have stations
            if any(node in self.original_stations_set for node in route):
                try:
                    arrival_energy = self.checker.energy_extractor(route)
                    for j in range(len(route)):
                        if route[j] in self.original_stations_set:
                            energy_cost[(i, j)] = arrival_energy[j]
                except:
                    continue

        if counter_stations == 0:
            return routes

        # Calculate removal bounds
        removal_lower = max(1, int(min(self.lower * counter_stations, 20)))
        removal_upper = max(1, int(min(self.upper * counter_stations, 40)))
        sigma = ceil(uniform(removal_lower, removal_upper))

        if not energy_cost:
            # Fallback to distance-based removal
            return self.worst_distance_removal(routes)

        # Sort by arrival energy (descending) - higher energy = worse usage
        sorted_stations = sorted(energy_cost, key=energy_cost.get, reverse=True)
        sigma = min(sigma, len(sorted_stations))
        removal_stations = sorted_stations[:sigma]

        return self._remove_stations_ultra_fast(routes, removal_stations)

    def full_removal(self, routes):
        """
        OPTIMIZED: Fast full removal with limited route processing
        Remove stations where EVs get full recharge
        """
        counter_stations = 0
        full_recharge_stations = []
        
        # OPTIMIZED: Process only first 10 routes for speed
        routes_to_process = routes[:10] if len(routes) > 10 else routes
        
        for i, route in enumerate(routes_to_process):
            for node in route:
                if node in self.original_stations_set:
                    counter_stations += 1
            
            if any(node in self.original_stations_set for node in route):
                try:
                    departure_energy = self.checker.energy_extractor_departure(route)
                    for j in range(len(route)):
                        if route[j] in self.original_stations_set:
                            # Check if departure energy is full (or very close to full)
                            if abs(departure_energy[j] - self.Q) < 0.01:  # Full recharge
                                full_recharge_stations.append((i, j))
                except:
                    continue

        if counter_stations == 0:
            return routes

        # Calculate removal bounds
        removal_lower = max(1, int(min(self.lower * counter_stations, 20)))
        removal_upper = max(1, int(min(self.upper * counter_stations, 40)))
        sigma = ceil(uniform(removal_lower, removal_upper))

        if not full_recharge_stations:
            # Fallback to distance-based removal
            return self.worst_distance_removal(routes)

        # Remove stations based on availability
        if len(full_recharge_stations) <= sigma:
            # Remove all full recharge stations
            removal_stations = full_recharge_stations
        else:
            # Randomly remove sigma full recharge stations
            removal_stations = sample(full_recharge_stations, sigma)

        return self._remove_stations_ultra_fast(routes, removal_stations)

    def worst_charge_usage_removal(self, routes):
        """
        OPTIMIZED: Fast worst charge usage removal with limited processing
        Remove stations visited with high battery levels to promote better energy usage
        """
        counter_stations = 0
        battery_usage = {}
        
        # OPTIMIZED: Process only first 10 routes for speed
        routes_to_process = routes[:10] if len(routes) > 10 else routes
        
        for i, route in enumerate(routes_to_process):
            for node in route:
                if node in self.original_stations_set:
                    counter_stations += 1
            
            if any(node in self.original_stations_set for node in route):
                try:
                    arrival_energies = self.checker.energy_extractor(route)
                    for j in range(len(route)):
                        if route[j] in self.original_stations_set:
                            # Higher arrival energy = worse usage = higher removal priority
                            battery_usage[(i, j)] = arrival_energies[j]
                except:
                    continue

        if counter_stations == 0:
            return routes

        # Calculate removal bounds
        removal_lower = max(1, int(min(self.lower * counter_stations, 20)))
        removal_upper = max(1, int(min(self.upper * counter_stations, 40)))
        sigma = ceil(uniform(removal_lower, removal_upper))

        if not battery_usage:
            # Fallback to distance-based removal
            return self.worst_distance_removal(routes)

        # Sort by arrival energy (descending) - remove stations with highest arrival energy first
        sorted_stations = sorted(battery_usage, key=battery_usage.get, reverse=True)
        sigma = min(sigma, len(sorted_stations))
        removal_stations = sorted_stations[:sigma]

        return self._remove_stations_ultra_fast(routes, removal_stations)