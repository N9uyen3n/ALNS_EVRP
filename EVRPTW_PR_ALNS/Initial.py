import string
from EVRPTW_PR_ALNS.mip_check import MIPCheck
from EVRPTW_PR_ALNS._algorithms.SI import StationInsertion
from EVRPTW_PR_ALNS.helper_function import Helper


class Heuristic:
    def __init__(self, parameters):
        """
        Take the parameter to initiate a helper instance
        :param parameters: parameter dict of a graph instance
        """
        self.parameters = parameters
        # SPEEDUP: Use single shared instances to avoid recreation
        self.checker = MIPCheck(self.parameters)
        self.SI = StationInsertion(self.parameters)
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
        
        # SPEEDUP: Pre-compute distances from depot for seeding
        self._depot_distances = {client: self.arcs["D0", client] for client in self.clients}
        
        # OPTIMIZED: Convert to sets for O(1) lookup
        self.clients_set = set(self.clients)
        self.stations_set = set(self.stations)
        self.original_stations_set = set(self.original_stations)
        
        # FIXED: Ensure depot_end is properly handled
        if isinstance(self.depot_end, str):
            self.depot_end = [self.depot_end]
        self.depot_end_set = set(self.depot_end)

    def initial_solution(self):
        """
        SPEEDUP: Optimized initial solution construction
        Function to get the initial feasible solution using heuristic combined with Greedy Station Insertion
        NEW: Respects Tmax constraint during construction and uses consistent energy consumption
        :return: list of routes for an instance
        """
        # create routes containing all feasible sub-route
        routes = []

        # create the first route and add to the routes
        route = ["D0", "D0_end"]
        routes.append(route)

        # create a route and add the nearest to the new route
        removal = self.clients[:]

        # if the removal is not empty, the iteration will not stop
        while removal:
            # define the current route as the last route in the routes list
            # hence now we are working with only one route
            current_route = routes[-1]
            
            # FIXED: Seed each new route with the customer closest to the depot (paper's rule)
            if current_route == ["D0", "D0_end"]:
                # SPEEDUP: Use pre-computed depot distances
                seed = min(removal, key=lambda c: self._depot_distances[c])
                candidate = ["D0", seed, "D0_end"]
                # NEW: Check feasibility including Tmax constraint
                if not self.helper.feasible_route(candidate):
                    candidate = self.SI.supplement_station_insertion(candidate)
                routes[-1] = candidate
                removal.remove(seed)
                continue
                
            # calculate the best customer with time and cargo constraints
            # define the temporary pointers
            best_insertion: string = None
            index_insertion: int = -1
            min_distance = float('inf')
            distance_record = min_distance

            # SPEEDUP: Pre-filter customers that can potentially fit in route
            cargo_available = self.C - sum(self.demand[node] for node in current_route if node in self.clients_set)
            feasible_customers = [c for c in removal if self.demand[c] <= cargo_available]
            
            if not feasible_customers:
                # No customers can fit due to cargo constraint - start new route
                routes.append(["D0", "D0_end"])
                continue

            # for this part, we must find the smallest feasible if there is any
            for client in feasible_customers:
                for i in range(1, len(current_route)):
                    # calculate the difference, trying to find the best one
                    difference = self.arcs[current_route[i], client] + self.arcs[current_route[i - 1], client] - \
                                 self.arcs[current_route[i], current_route[i - 1]]
                    if difference < min_distance:
                        # find a smaller one, but check the feasibility first
                        # NEW: Use enhanced feasibility check that includes Tmax
                        candidate_route = current_route[:i] + [client] + current_route[i:]
                        if self.helper.feasible_route(candidate_route):
                            min_distance = difference
                            best_insertion = client
                            index_insertion = i

            # after this smaller search, check if the recorder has updated
            # if yes, then we find a smaller feasible customer that can be added to the route and update the current
            if min_distance < distance_record:
                new_route = current_route[:index_insertion] + [best_insertion] + current_route[index_insertion:]
                routes[-1] = new_route
                removal.remove(best_insertion)
            # if after the search, there is no customer can be added to the route
            # we loop again to find the customer with a station
            else:
                # create the candidates and then compare the total distance if feasible
                candidates = []
                for client in feasible_customers:
                    for i in range(1, len(current_route)):
                        new_route = current_route[:i] + [client] + current_route[i:]
                        # NEW: Check basic constraints first, then try station insertion if needed
                        if self.helper.cargo_check(new_route) and self.helper.time(new_route):
                            if not self.helper.energy(new_route):
                                # Energy infeasible - try station insertion
                                new_route = self.SI.supplement_station_insertion(new_route)
                            # Final feasibility check including Tmax
                            if self.helper.feasible_route(new_route):
                                candidates.append(new_route)
                
                # when the loop finish, we proceed with the situation of all new routes
                # if the candidates are not empty:
                if candidates:
                    # if there is one feasible
                    feasible_candidates = [c for c in candidates if self.helper.feasible_route(c)]
                    if feasible_candidates:
                        # NEW: Use route_objective_time instead of distance_one_route for objective-based selection
                        add_route = min(feasible_candidates, key=self.helper.route_objective_time)
                        routes[-1] = add_route
                        for client in add_route:
                            if client in self.clients_set and client not in current_route:
                                removal.remove(client)
                    else:
                        # No feasible insertion found - start new route
                        if current_route != ["D0", "D0_end"]:
                            routes.append(["D0", "D0_end"])
                        # if the new route construction is already in, meaning the infinite loop is on
                        else:
                            # Force insertion with station support
                            forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                            routes[-1] = forced_route
                            removal.remove(removal[0])
                else:
                    # this is because the candidates are empty, since the route cannot meet time or cargo constraint
                    routes.append(["D0", "D0_end"])
        
        return routes
    
    def _energy_feasible_route(self, route):
        """
        FIXED: Helper method to check energy feasibility using centralized energy consumption
        This ensures consistency with the rest of the system
        """
        if len(route) < 2:
            return True
        
        try:
            current_energy = self.Q
            
            for i in range(len(route) - 1):
                current_node = route[i]
                next_node = route[i + 1]
                
                # Recharge at station if needed (simplified logic)
                if current_node in self.original_stations_set and i > 0:
                    # For initial solution, just assume full recharge at stations
                    current_energy = self.Q
                
                # FIXED: Use centralized energy consumption method
                energy_consumption = self.helper.get_energy_consumption(current_node, next_node)
                current_energy -= energy_consumption
                
                if current_energy < -1e-6:
                    return False
            
            return True
            
        except (KeyError, ValueError):
            return False
    
    def _time_feasible_route(self, route):
        """
        FIXED: Helper method to check time feasibility with consistent time matrix usage
        """
        if len(route) < 2:
            return True
        
        try:
            current_time = self.ready_time[route[0]]
            
            for i in range(len(route) - 1):
                current_node = route[i]
                next_node = route[i + 1]
                
                # Add service time
                if current_node in self.clients_set:
                    current_time += self.service_time.get(current_node, 0)
                elif current_node in self.original_stations_set and i > 0:
                    # Add charging time if at station (simplified)
                    current_time += self.Q * self.g  # Assume full charge
                
                # Travel to next node - FIXED: Use consistent time matrix
                travel_time = self.times[(current_node, next_node)]
                current_time += travel_time
                
                # Check time window violation
                if current_time > self.due_date[next_node] + 1e-6:
                    return False
                
                # Wait if arrived too early
                if current_time < self.ready_time[next_node]:
                    current_time = self.ready_time[next_node]
            
            return True
            
        except (KeyError, ValueError, ZeroDivisionError):
            return False