from EVRPTW_PR_ALNS.mip_check import MIPCheck
from EVRPTW_PR_ALNS.helper_function import Helper
from EVRPTW_PR_ALNS.preprocess_strategies import FRVCPPreprocessor


class StationInsertion:
    def __init__(self, parameters):
        """
        Collection of station insertion _algorithms
        :param parameters: parameters of a graph instance
        """
        self.parameters = parameters
        self.Q = self.parameters["Q"]
        self.depot_start = self.parameters["depot_start"]
        self.original_stations = self.parameters["original_stations"]
        self.clients = self.parameters["clients"]
        self.arcs = self.parameters["arcs"]
        self.h = self.parameters["h"]
        self.checker = MIPCheck(self.parameters)
        self.helper = Helper(self.parameters)
        
        # NEW: Add preprocessor support
        self.times = parameters.get("normal_times", parameters.get("times"))
        self.service_time = parameters["service_time"]
        self.Tmax = parameters.get("max_travel_time", float("inf"))
        self.preproc = FRVCPPreprocessor(self.parameters, self.checker)
        
        # Convert to sets for faster lookup
        self.original_stations_set = set(self.original_stations)
        self.clients_set = set(self.clients)

    def _base_travel_plus_service(self, route):
        """Compute base travel + service time for a route (no charging time)"""
        try:
            bd = self.checker.route_breakdown(route)
            return bd["travel"] + bd["service"]
        except:
            # Fallback calculation if route_breakdown fails
            total_time = 0.0
            for i in range(len(route) - 1):
                total_time += self.times.get((route[i], route[i+1]), 0)
            for node in route:
                if node in self.clients_set:
                    total_time += self.service_time.get(node, 0)
            return total_time

    def greedy_station_insertion(self, route):
        """
        This is the function to repair the route using station insertion
        :param route: The route needs to be performed station insertion
        :return: return feasible or the argument original infeasible one
        """
        # NEW: Use enhanced feasibility check
        if self.helper.feasible_route(route):
            return route

        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)

        arrival_energy = self.Q
        for i in range(len(route)):
            if route[i] in self.depot_start + self.original_stations:
                arrival_energy = self.Q
            else:
                # FIXED: Use centralized energy consumption instead of direct h * distance
                arrival_energy -= self.checker.get_energy_consumption(route[i - 1], route[i])

            # find the first negative energy level of a customer
            if arrival_energy < 0:
                # start the insertion process
                # track the current arc and prepare to track all arcs before a station or depot_start
                found_feasible = False
                for k in range(i):
                    # FIXED: Don't give up early - break this arc, continue to earlier arcs
                    if route[i - k - 1] in self.depot_start + self.original_stations:
                        break  # break this arc search, continue the for-k loop
                    # else we get all possible station insertion at this arc and see whether there is feasible
                    else:
                        # here we don't directly use min since if there is no feasible, the min will give warning
                        candidates = []
                        prev_node = route[i - k - 1]
                        curr_node = route[i - k]
                        
                        for station in self.original_stations:
                            # NEW: Apply Montoya preprocessor filters
                            if not self.preproc.passes_all_between(base_ts, prev_node, station, curr_node):
                                continue  # Skip this station candidate
                            
                            candidates.append(route[:i - k] + [station] + route[i - k:])

                        # check whether there is feasible, if there is, find the best insertion
                        # NEW: Use enhanced feasibility check that includes Tmax
                        feasible_candidates = [c for c in candidates if self.helper.feasible_route(c)]
                        if feasible_candidates:
                            # NEW: Use route_objective_time instead of route_total_time
                            new_route = min(feasible_candidates, key=self.helper.route_objective_time)
                            return new_route
                        # if there is no feasible station insertion at this arc, continue to the previous arc
                        else:
                            continue
                
                # FIXED: If no feasible insertion was found across scanned arcs, fallback to broader search
                if not found_feasible:
                    return self.greedy_station_insertion_sn(route)
                
                # if we find the first negative, no need to continue to the next negative, we break the loop
                break
        return route

    def greedy_station_insertion_comparison(self, route):
        """
        Compare the arc leading to the negative customer and the previous arc
        :param route: the list of nodes
        :return: the new route after repair or the argument if infeasible
        """
        # NEW: Use enhanced feasibility check
        if self.helper.feasible_route(route):
            return route

        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)

        arrival_energy = self.Q
        for i in range(len(route)):
            if route[i] in self.depot_start + self.original_stations:
                arrival_energy = self.Q
            else:
                # FIXED: Use centralized energy consumption instead of direct h * distance
                arrival_energy -= self.checker.get_energy_consumption(route[i - 1], route[i])

            # find the first negative energy level of a customer
            if arrival_energy < 0:
                # start the insertion process
                # check first the index and the three nodes
                # there should be three nodes, the current one and previous two, so the index should be greater than 2
                # since we insert station into the two arcs, the three nodes should be all clients
                # or there should not be any depot_start or stations in the three nodes

                # if we cannot compare because impossible to insert in either arc, we use GSI above
                if not (i >= 2 and route[i - 1] in self.clients and route[i - 2] in self.clients):
                    return self.greedy_station_insertion(route)
                # else, we find the two minimum at the two arcs
                else:
                    # NEW: Apply preprocessor filters before finding minimum stations
                    valid_stations_1 = []
                    valid_stations_2 = []
                    
                    for station in self.original_stations:
                        # Check first arc (i-1 to i)
                        if self.preproc.passes_all_between(base_ts, route[i - 1], station, route[i]):
                            valid_stations_1.append(station)
                        
                        # Check second arc (i-2 to i-1)
                        if self.preproc.passes_all_between(base_ts, route[i - 2], station, route[i - 1]):
                            valid_stations_2.append(station)
                    
                    if not valid_stations_1 and not valid_stations_2:
                        return self.greedy_station_insertion(route)
                    
                    insertion1 = None
                    insertion2 = None
                    
                    if valid_stations_1:
                        insertion1 = min(
                            valid_stations_1,
                            key=lambda station: self.arcs[station, route[i - 1]] + self.arcs[
                                station, route[i]] -
                                                self.arcs[route[i - 1], route[i]]
                        )
                        
                    if valid_stations_2:
                        insertion2 = min(
                            valid_stations_2,
                            key=lambda station: self.arcs[station, route[i - 2]] + self.arcs[
                                station, route[i - 1]] -
                                                self.arcs[route[i - 2], route[i - 1]]
                        )
                    
                    new_route1 = route[:i] + [insertion1] + route[i:] if insertion1 else None
                    new_route2 = route[:i - 1] + [insertion2] + route[i - 1:] if insertion2 else None

                    # compare and then check the feasibility
                    # NEW: Use enhanced feasibility check
                    feasible1 = new_route1 is not None and self.helper.feasible_route(new_route1)
                    feasible2 = new_route2 is not None and self.helper.feasible_route(new_route2)
                    
                    # if both feasible, find the less one
                    if feasible1 and feasible2:
                        # NEW: Use route_objective_time instead of route_total_time
                        if self.helper.route_objective_time(new_route1) < self.helper.route_objective_time(new_route2):
                            return new_route1
                        else:
                            return new_route2
                    # if neither feasible, use GSI
                    elif not feasible1 and not feasible2:
                        return self.greedy_station_insertion_sn(route)
                    # if only one is feasible, return that one
                    else:
                        if feasible1:
                            return new_route1
                        else:
                            return new_route2
                # break the for loop if we find the first negative
                break
        return route

    def greedy_station_insertion_comparison_all(self, route):
        """
        General and improved form of greedy_station_insertion_comparison
        """
        # NEW: Use enhanced feasibility check
        if self.helper.feasible_route(route):
            return route

        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)

        arrival_energy = self.Q
        departure_energy = self.Q

        for i in range(len(route)):
            # at this index the arrival is first to update
            if route[i] == "D0":
                arrival_energy = self.Q
            else:
                # FIXED: Use centralized energy consumption instead of direct h * distance
                arrival_energy = departure_energy - self.checker.get_energy_consumption(route[i - 1], route[i])

            if route[i] in self.depot_start + self.original_stations:
                departure_energy = self.Q
            else:
                departure_energy = arrival_energy

            # find the first negative energy level of a node, could be customer, could be station
            if arrival_energy < 0:
                # start the insertion process
                # find all minimals (but not necessarily feasible of each arc)
                candidates = []
                for k in range(i):
                    # for each arc, we find the min on this arc, after applying preprocessor filters
                    prev_node = route[i - k - 1]
                    curr_node = route[i - k]
                    
                    valid_stations = []
                    for station in self.original_stations:
                        # NEW: Apply preprocessor filters
                        if self.preproc.passes_all_between(base_ts, prev_node, station, curr_node):
                            valid_stations.append(station)
                    
                    if valid_stations:
                        best_insertion = min(
                            valid_stations,
                            key=lambda insertion: self.arcs[route[i-k], insertion] + self.arcs[route[i-k-1], insertion] -
                                                  self.arcs[route[i-k], route[i-k-1]]
                        )
                        candidates.append(route[:i-k] + [best_insertion] + route[i-k:])
                
                # NEW: Filter by enhanced feasibility and use objective time
                feasible_candidates = [c for c in candidates if self.helper.feasible_route(c)]
                if feasible_candidates:
                    return min(feasible_candidates, key=self.helper.route_objective_time)
                else:
                    return self.greedy_station_insertion_sn(route)
                # if we find the first negative, no need to continue to the next negative, we break the loop
                break
        return route

    def best_station_insertion(self, route):
        """
        Strong version of greedy insertion algorithm
        :param route: a list of nodes
        :return: return the repaired route or argument itself if infeasible
        """
        # NEW: Use enhanced feasibility check
        if self.helper.feasible_route(route):
            return route

        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)

        arrival_energy = self.Q
        for i in range(len(route)):
            if route[i] in self.depot_start + self.original_stations:
                arrival_energy = self.Q
            else:
                # FIXED: Use centralized energy consumption instead of direct h * distance
                arrival_energy -= self.checker.get_energy_consumption(route[i - 1], route[i])

            # find the first negative energy level of a customer
            if arrival_energy < 0:
                # create a list to store all the feasible new routes
                candidates = []
                # start the insertion process
                # this is for traverse all arcs
                for k in range(i):
                    # from the definition above, the index must be larger or equal to 1, no need to check
                    # we traverse the arcs until we reach a station or the depot_start
                    if route[i - k - 1] in self.depot_start + self.original_stations:
                        break
                    # else we get the min feasible distance on this arc
                    else:
                        # create the list to contain all routes after station insertion
                        all_feasible = []
                        prev_node = route[i - k - 1]
                        curr_node = route[i - k]
                        
                        for station in self.original_stations:
                            # NEW: Apply preprocessor filters
                            if not self.preproc.passes_all_between(base_ts, prev_node, station, curr_node):
                                continue
                            
                            all_feasible.append(route[:i - k] + [station] + route[i - k:])
                        
                        # check if there is feasible or not
                        # NEW: Use enhanced feasibility check
                        feasible_routes = [r for r in all_feasible if self.helper.feasible_route(r)]
                        if feasible_routes:
                            # NEW: Use route_objective_time instead of route_total_time
                            candidate = min(feasible_routes, key=self.helper.route_objective_time)
                            candidates.append(candidate)
                        # if there is no feasible, we continue to the next arc
                        else:
                            continue

                # after traversing all arcs backwards before any station or the depot_start
                # test if the candidates are empty
                if candidates:
                    # NEW: Use route_objective_time instead of route_total_time
                    return min(candidates, key=self.helper.route_objective_time)
                # since we find the first negative, no need to continue
                break
        return route

    def greedy_station_insertion_sn(self, route):
        """
        This is the function to repair the route using station insertion finding the first negative including stations
        :param route: The route needs to be performed station insertion
        :return: return feasible or the argument original infeasible one
        """
        # NEW: Use enhanced feasibility check
        if self.helper.feasible_route(route):
            return route

        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)

        arrival_energy = self.Q
        departure_energy = self.Q

        for i in range(len(route)):
            # at this index the arrival is first to update
            if route[i] == "D0":
                arrival_energy = self.Q
            else:
                # FIXED: Use centralized energy consumption instead of direct h * distance
                arrival_energy = departure_energy - self.checker.get_energy_consumption(route[i - 1], route[i])

            if route[i] in self.depot_start + self.original_stations:
                departure_energy = self.Q
            else:
                departure_energy = arrival_energy

            # find the first negative energy level of a node, could be customer, could be station
            if arrival_energy < 0:
                # start the insertion process
                # track the current arc and prepare to track all arcs before a station or depot_start
                for k in range(i):
                    candidates = []
                    prev_node = route[i - k - 1]
                    curr_node = route[i - k]
                    
                    for station in self.original_stations:
                        # NEW: Apply preprocessor filters
                        if not self.preproc.passes_all_between(base_ts, prev_node, station, curr_node):
                            continue
                        
                        candidates.append(route[:i - k] + [station] + route[i - k:])

                    # check whether there is feasible, if there is, find the best insertion
                    # NEW: Use enhanced feasibility check
                    feasible_candidates = [c for c in candidates if self.helper.feasible_route(c)]
                    if feasible_candidates:
                        # NEW: Use route_objective_time instead of route_total_time
                        new_route = min(feasible_candidates, key=self.helper.route_objective_time)
                        return new_route
                    # if there is no feasible station insertion at this arc, continue to the previous arc
                    else:
                        continue
                # if we find the first negative, no need to continue to the next negative, we break the loop
                break
        return route

    def best_station_insertion_sn(self, route):
        """
        This is the modified version of the best station insertion, find the first negative and backwards until start
        :param route: list of nodes, to be repaired route
        :return: updated route if feasible otherwise the original infeasible route
        """
        # NEW: Use enhanced feasibility check
        if self.helper.feasible_route(route):
            return route

        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)

        arrival_energy = self.Q
        departure_energy = self.Q

        for i in range(len(route)):
            # at this index the arrival is first to update
            if route[i] == "D0":
                arrival_energy = self.Q
            else:
                # FIXED: Use centralized energy consumption instead of direct h * distance
                arrival_energy = departure_energy - self.checker.get_energy_consumption(route[i - 1], route[i])

            if route[i] in self.depot_start + self.original_stations:
                departure_energy = self.Q
            else:
                departure_energy = arrival_energy

            # find the first negative energy level of a node, could be customer, could be station
            if arrival_energy < 0:
                # create a list to store all the feasible new routes
                candidates = []
                # start the insertion process
                # this is for traverse all arcs
                for k in range(i):
                    # create the list to contain all routes after station insertion
                    all_feasible = []
                    prev_node = route[i - k - 1]
                    curr_node = route[i - k]
                    
                    for station in self.original_stations:
                        # NEW: Apply preprocessor filters
                        if not self.preproc.passes_all_between(base_ts, prev_node, station, curr_node):
                            continue
                        
                        all_feasible.append(route[:i - k] + [station] + route[i - k:])
                    
                    # check if there is feasible or not
                    # NEW: Use enhanced feasibility check
                    feasible_routes = [r for r in all_feasible if self.helper.feasible_route(r)]
                    if feasible_routes:
                        # NEW: Use route_objective_time instead of route_total_time
                        candidate = min(feasible_routes, key=self.helper.route_objective_time)
                        candidates.append(candidate)
                    # if there is no feasible, we continue to the next arc
                    else:
                        continue

                # after traversing all arcs backwards before any station or the depot_start
                # test if the candidates are empty
                if candidates:
                    # NEW: Use route_objective_time instead of route_total_time
                    return min(candidates, key=self.helper.route_objective_time)
                # since we find the first negative, no need to continue
                break
        return route

    def supplement_station_insertion(self, route):
        """
        This is a station insertion function to perfectly repair a route
        :param route: a list of nodes
        :return: the perfectly repaired route (highly possible to be feasible)
        """
        # set a counter and threshold to avoid infinite loop
        original_route = route
        threshold = 5
        counter = 0
        
        # NEW: Compute base time once for preprocessor
        base_ts = self._base_travel_plus_service(route)
        
        # start the while loop, as long as the route is not feasible, continue to update
        while not self.helper.feasible_route(route):
            counter += 1
            if counter >= threshold:
                return original_route
            # assign the route to the algorithm to process, return another route
            route = self.greedy_station_insertion_sn(route)
            # if the updated route is feasible, then we return the feasible route
            if self.helper.feasible_route(route):
                return route
            # if the route is the same, meaning the algorithm can not find a feasible one, we add station manually
            else:
                arrival_energy = self.Q
                departure_energy = self.Q

                route_copy = route[:]
                for i in range(len(route_copy)):
                    # at this index the arrival is first to update
                    if route[i] == "D0":
                        arrival_energy = self.Q
                    else:
                        # FIXED: Use centralized energy consumption instead of direct h * distance
                        arrival_energy = departure_energy - self.checker.get_energy_consumption(route[i - 1], route[i])

                    if route[i] in self.depot_start + self.original_stations:
                        departure_energy = self.Q
                    else:
                        departure_energy = arrival_energy

                    if arrival_energy < 0:
                        # if the insertion location is right after depot_start or before the depot_end
                        if route_copy[i] == "D0_end" or route_copy[i-1] == "D0":
                            stations_search = self.original_stations[:]
                            if "S0" in self.original_stations:
                                stations_search.remove("S0")
                            
                            # NEW: Apply preprocessor filters even for manual insertion
                            valid_stations = []
                            prev_node = route[i-1]
                            curr_node = route[i]
                            
                            for station in stations_search:
                                if self.preproc.is_valid_insertion(prev_node, station, curr_node):
                                    valid_stations.append(station)
                            
                            if valid_stations:
                                insertion = min(
                                    valid_stations,
                                    key=lambda station: self.arcs[route[i], station] + self.arcs[route[i - 1], station] -
                                                        self.arcs[route[i], route[i - 1]]
                                )
                            else:
                                # Fallback to original logic if no valid stations
                                insertion = min(
                                    stations_search,
                                    key=lambda station: self.arcs[route[i], station] + self.arcs[route[i - 1], station] -
                                                        self.arcs[route[i], route[i - 1]]
                                )
                            route = route[:i] + [insertion] + route[i:]
                        else:
                            # NEW: Apply preprocessor filters for regular manual insertion
                            valid_stations = []
                            prev_node = route[i-1]
                            curr_node = route[i]
                            
                            for station in self.original_stations:
                                if self.preproc.is_valid_insertion(prev_node, station, curr_node):
                                    valid_stations.append(station)
                            
                            if valid_stations:
                                insertion = min(
                                    valid_stations,
                                    key=lambda station: self.arcs[route[i], station] + self.arcs[route[i - 1], station] -
                                                        self.arcs[route[i], route[i - 1]]
                                )
                            else:
                                # Fallback to original logic if no valid stations
                                insertion = min(
                                    self.original_stations,
                                    key=lambda station: self.arcs[route[i], station] + self.arcs[route[i - 1], station] -
                                                        self.arcs[route[i], route[i - 1]]
                                )
                            route = route[:i] + [insertion] + route[i:]
                        # we find the first negative, so break the loop
                        break
        return route