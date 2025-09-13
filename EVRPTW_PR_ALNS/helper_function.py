import string
from EVRPTW_PR_ALNS.mip_check import MIPCheck


class Helper:
    def __init__(self, parameters):
        """
        Take the parameter to initiate a helper instance
        :param parameters: parameter dict of a graph instance
        """
        self.parameters = parameters
        # SPEEDUP: Use single shared MIPCheck instance
        self.checker = MIPCheck(self.parameters)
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
        
        # FIXED: Ensure depot_end is properly handled as a set
        if isinstance(self.depot_end, str):
            self.depot_end = [self.depot_end]
        self.depot_end_set = set(self.depot_end)
        
        # Convert other collections to sets for O(1) lookup
        self.clients_set = set(self.clients)
        self.stations_set = set(self.stations)
        self.depot_start_set = set(self.depot_start)
        self.original_stations_set = set(self.original_stations)

    # NEW: Primary objective functions (travel + charging time)
    def route_objective_time(self, route: list) -> float:
        """Return objective time for a route (travel + charging time)"""
        return self.checker.route_objective_time(route)

    def objective_time_list(self, routes: list) -> float:
        """
        SPEEDUP: Optimized total objective time calculation
        Return total objective time for whole solution
        """
        return sum(self.checker.route_objective_time(route) for route in routes)

    # NEW: Duration functions (travel + charging + service + waiting)
    def route_duration(self, route: list) -> float:
        """Return total duration for a route (travel + service + waiting + charging)"""
        return self.checker.route_duration(route)

    def total_duration_list(self, routes: list) -> float:
        """
        SPEEDUP: Optimized total duration calculation
        Return total duration for whole solution
        """
        return sum(self.checker.route_duration(route) for route in routes)

    # NEW: Enhanced feasibility checks
    def feasible_route(self, route: list) -> bool:
        """Check if route is completely feasible (including Tmax constraint)"""
        return self.checker.route_feasible(route) and self.cargo_check(route) and self.depot_check(route)

    def feasible_solution(self, routes: list) -> bool:
        """
        SPEEDUP: Optimized feasibility check with early termination
        Check if entire solution is feasible
        """
        for route in routes:
            if not self.feasible_route(route):
                return False
        return True

    # FIXED: Ensure energy calls go through centralized method
    def energy(self, route: list) -> bool:
        """Delegate energy check to MIPCheck for consistency"""
        return self.checker.energy(route)

    def time(self, route: list) -> bool:
        """Delegate time check to MIPCheck for consistency"""
        return self.checker.time(route)

    # Legacy methods for backwards compatibility
    def route_total_time(self, route: list) -> float:
        """Legacy method - now returns duration for backwards compatibility"""
        return self.route_duration(route)

    def total_time_list(self, routes: list) -> float:
        """Legacy method - now returns total duration for backwards compatibility"""
        return self.total_duration_list(routes)

    def feasible(self, routes: list) -> bool:
        """Legacy method - delegates to feasible_solution"""
        return self.feasible_solution(routes)

    def get_routes_dict(self, incidence_dict):
        """
        This the function to get all routes from the solution, a list contains lists, two-dimensional arrays
        :param incidence_dict: binary arcs with 0 and 1
        :return: list of routes
        """
        routes = []
        for i in self.all_nodes:
            if incidence_dict["D0", i] == 1:
                routes.append(self.get_route_dict(incidence_dict, ["D0"], i))
        return routes

    def get_route_dict(self, incidence_dict, list_of_nodes, node: string):
        """
        This is a recursive function to get just one route from the incidence dict matrix
        :param incidence_dict: binary arcs with 0 and 1
        :param list_of_nodes: the route list
        :param node: the current node pointer
        :return: list, representing one route
        """
        list_of_nodes.append(node)
        if node == "D0_end":
            return list_of_nodes

        for i in self.all_nodes:
            if incidence_dict[node, i] == 1:
                return self.get_route_dict(incidence_dict, list_of_nodes, i)

    def vehicle_number_dict(self, incidence_dict):
        """
        This is the function to get the number of vehicles from incidence dict matrix
        :param incidence_dict: binary arcs with 0 and 1
        :return: int, the number of vehicles in the solution
        """
        return sum(incidence_dict["D0", j] for j in self.all_nodes)

    def vehicle_number_list(self, routes):
        """
        This is the function to get the number of vehicles from list of all routes
        :param routes: the list of routes
        :return: the length of the list which is the number of vehicles
        """
        return len(routes)

    def total_distance_dict(self, incidence_dict):
        """
        This is the function to get the total distance from the incidence dict matrix
        :param incidence_dict: the binary arcs with 0 and 1
        :return: the total traveled distance
        """
        return sum(self.arcs[i, j] * incidence_dict[i, j] for i in self.all_nodes for j in self.all_nodes)

    def total_distance_list(self, routes):
        """
        SPEEDUP: Optimized distance calculation
        This is the function to get total distance form all the routes
        :param routes: list of all routes
        :return: total distance of the graph
        """
        return sum(self.distance_one_route(route) for route in routes)

    def distance_one_route(self, route):
        """
        SPEEDUP: Optimized single route distance calculation
        This is the function to get the total distance of a route
        :param route: list of nodes
        :return: distance of a route
        """
        if len(route) < 2:
            return 0.0
        
        total_distance = 0.0
        for i in range(len(route) - 1):
            current_node = route[i]
            next_node = route[i + 1]
            if next_node == "D0_end":
                total_distance += self.arcs[current_node, next_node]
                break
            else:
                total_distance += self.arcs[current_node, next_node]
        return total_distance

    def cargo_check(self, route):
        """
        SPEEDUP: Optimized cargo check with early termination and set lookup
        This is the function to check the cargo feasibility for a route
        :param route: one route of one vehicle
        :return: if the cargo on this route is feasible
        """
        total_demand = 0.0
        for node in route:
            if node in self.clients_set:  # OPTIMIZED: Use set lookup
                total_demand += self.demand[node]
                if total_demand > self.C:  # Early termination
                    return False
        return True

    def depot_check(self, route):
        """
        SPEEDUP: Optimized depot check with early validation and set operations
        This is the function to check if for a route, the start is D0 and the end is D0_end
        :param route: list of nodes of a route
        :return: true if yes and false otherwise
        """
        if len(route) < 2:
            return False
        
        # FIXED: Check start and end first (most likely to fail) with proper set membership
        if route[0] not in self.depot_start_set or route[-1] not in self.depot_end_set:
            return False
        
        # Check for duplicates (count should be exactly 1 each)
        d0_count = sum(1 for node in route if node in self.depot_start_set)
        d0_end_count = sum(1 for node in route if node in self.depot_end_set)
        
        return d0_count == 1 and d0_end_count == 1

    def invalidate_route_cache(self, route):
        """
        SPEEDUP: Helper method to invalidate cache for a specific route
        Call this when a route is modified to keep cache fresh
        """
        self.checker.invalidate_cache_for_route(route)

    def clear_all_caches(self):
        """
        SPEEDUP: Helper method to clear all caches
        Call this when parameters change significantly
        """
        self.checker.clear_cache()
        
    def get_energy_consumption(self, node_i, node_j):
        """
        FIXED: Centralized energy consumption method
        All energy consumption calls should go through this method for consistency
        """
        return self.checker.get_energy_consumption(node_i, node_j)