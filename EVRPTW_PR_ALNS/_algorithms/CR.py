from EVRPTW_PR_ALNS.mip_check import MIPCheck
from EVRPTW_PR_ALNS.helper_function import Helper
from math import ceil, floor
from random import uniform, sample, random


class CustomerRemoval:
    def __init__(self, parameters):
        """
        This is a constructor to create a customer removal object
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
        self.locations = self.parameters["locations"]
        self.Q = self.parameters["Q"]
        self.C = self.parameters["C"]
        self.g = self.parameters["g"]
        self.h = self.parameters["h"]
        self.v = self.parameters["v"]
        
        # OPTIMIZED: Tighter customer removal ranges for better repair efficiency
        self.removal_lower = int(min(0.08 * len(self.clients), 30))  # Reduced from 0.1
        self.removal_upper = int(min(0.20 * len(self.clients), 60))  # Reduced from 0.4
        
        self.worst_removal_factor = 4
        self.shaw_removal_factor = 10
        # FIXED: Align Shaw prev/next parameters to (5, 1, 13, 0.25)
        self.phi1 = 5        # was 5 in paper
        self.phi2 = 1        # was 1 in paper  
        self.phi3 = 13       # FIXED: was 0.15, now 13 as requested
        self.phi4 = 0.25     # was 0.25 in paper
        self.routes_number_lower = 0.1
        self.mr = 0.3
        self.increment = 15
        self.removal = []

    def reset_removal(self):
        """
        Void function, reset the removal list
        """
        self.removal = []

    def random_removal(self, routes):
        """
        SPEEDUP: Avoid deepcopy - use shallow copy and list comprehension
        This is the function to randomly remove customers from the feasible solution
        :param routes: feasible routes
        :return still a feasible solution without some customers and add the removed to the removal_list
        """
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))
        # use sample to update the removal list, containing the customers to be removed
        self.removal = sample(self.clients, gamma)
        
        # SPEEDUP: Use list comprehension instead of deepcopy and nested loops
        routes_removal = []
        for route in routes:
            new_route = [node for node in route if node not in self.removal]
            routes_removal.append(new_route)
        
        return routes_removal

    def _remove_nodes_optimized(self, routes, nodes_to_remove, include_preceding=False, include_succeeding=False):
        """
        SPEEDUP: Optimized node removal without NumPy arrays
        Helper method to efficiently remove nodes and optionally their neighboring stations
        """
        new_routes = []
        
        for route in routes:
            if not route:
                new_routes.append([])
                continue
                
            indices_to_remove = set()
            
            # Find all indices to remove
            for j, node in enumerate(route):
                if node in nodes_to_remove:
                    indices_to_remove.add(j)
                    
                    # Add preceding station if requested
                    if include_preceding and j > 0 and route[j-1] in self.original_stations:
                        indices_to_remove.add(j-1)
                    
                    # Add succeeding station if requested  
                    if include_succeeding and j < len(route) - 1 and route[j+1] in self.original_stations:
                        indices_to_remove.add(j+1)
            
            # Build new route excluding removed indices
            new_route = [route[j] for j in range(len(route)) if j not in indices_to_remove]
            new_routes.append(new_route)
            
        return new_routes

    def random_removal_prev(self, routes):
        """
        SPEEDUP: Use optimized removal helper
        This is the function to remove the previous station
        @param routes: solution
        @return: new routes (probably not feasible)
        """
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))
        # use sample to update the removal list, containing the customers to be removed
        self.removal = sample(self.clients, gamma)

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True)

    def random_removal_next(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))
        # use sample to update the removal list, containing the customers to be removed
        self.removal = sample(self.clients, gamma)

        return self._remove_nodes_optimized(routes, self.removal, include_succeeding=True)

    def worst_distance_removal(self, routes):
        """SPEEDUP: Avoid deepcopy"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # define the distance cost dict to store the key and value
        distance_cost = {}

        for route in routes:
            for i in range(1, len(route) - 1):  # FIXED: Avoid depot indices
                if route[i] in self.clients:
                    distance_cost[route[i]] = self.arcs[route[i], route[i - 1]] + self.arcs[route[i], route[i + 1]]

        if not distance_cost:  # No customers found
            return routes

        # sort the dict according to the descending order
        sorted_customers = sorted(distance_cost, key=distance_cost.get, reverse=True)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.worst_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        # SPEEDUP: Use list comprehension instead of deepcopy
        routes_removal = []
        for route in routes:
            new_route = [node for node in route if node not in self.removal]
            routes_removal.append(new_route)
        
        return routes_removal

    def worst_distance_removal_prev(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # define the distance cost dict to store the key and value
        distance_cost = {}

        for route in routes:
            for i in range(1, len(route) - 1):
                if route[i] in self.clients:
                    distance_cost[route[i]] = self.arcs[route[i], route[i - 1]] + self.arcs[route[i], route[i + 1]]

        if not distance_cost:
            return routes

        # sort the dict according to the descending order
        sorted_customers = sorted(distance_cost, key=distance_cost.get, reverse=True)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.worst_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def worst_distance_removal_next(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # define the distance cost dict to store the key and value
        distance_cost = {}

        for route in routes:
            for i in range(1, len(route) - 1):
                if route[i] in self.clients:
                    distance_cost[route[i]] = self.arcs[route[i], route[i - 1]] + self.arcs[route[i], route[i + 1]]

        if not distance_cost:
            return routes

        # sort the dict according to the descending order
        sorted_customers = sorted(distance_cost, key=distance_cost.get, reverse=True)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.worst_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def worst_time_removal(self, routes):
        """SPEEDUP: Avoid deepcopy"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # define the time cost dict to store the key and value
        time_cost = {}

        for route in routes:
            # for each route, extract the one to one corresponding arrival time
            try:
                arrival_time = self.checker.time_extractor(route)
                for i in range(len(route)):
                    if route[i] in self.clients:
                        time_cost[route[i]] = abs(arrival_time[i] - self.ready_time[route[i]])
            except:
                continue

        if not time_cost:
            return routes

        # sort the dict according to the descending order
        sorted_customers = sorted(time_cost, key=time_cost.get, reverse=True)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.worst_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        # SPEEDUP: Use list comprehension instead of deepcopy
        routes_removal = []
        for route in routes:
            new_route = [node for node in route if node not in self.removal]
            routes_removal.append(new_route)
        
        return routes_removal

    def worst_time_removal_prev(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # define the time cost dict to store the key and value
        time_cost = {}

        for route in routes:
            # for each route, extract the one to one corresponding arrival time
            try:
                arrival_time = self.checker.time_extractor(route)
                for i in range(len(route)):
                    if route[i] in self.clients:
                        time_cost[route[i]] = abs(arrival_time[i] - self.ready_time[route[i]])
            except:
                continue

        if not time_cost:
            return routes

        # sort the dict according to the descending order
        sorted_customers = sorted(time_cost, key=time_cost.get, reverse=True)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.worst_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def worst_time_removal_next(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list to be empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # define the time cost dict to store the key and value
        time_cost = {}

        for route in routes:
            # for each route, extract the one to one corresponding arrival time
            try:
                arrival_time = self.checker.time_extractor(route)
                for i in range(len(route)):
                    if route[i] in self.clients:
                        time_cost[route[i]] = abs(arrival_time[i] - self.ready_time[route[i]])
            except:
                continue

        if not time_cost:
            return routes

        # sort the dict according to the descending order
        sorted_customers = sorted(time_cost, key=time_cost.get, reverse=True)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.worst_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def shaw_removal(self, routes, phi1=None, phi2=None, phi3=None, phi4=None):
        """
        SPEEDUP: Avoid deepcopy
        FIXED: Shaw removal with paper's exact parameters
        Rij = phi1 * dij + phi2 * |ei - ej| + phi3 * lij + phi4 * |ui - uj|
        lij is -1 if nodes i and j are in the same route, +1 otherwise
        """
        # Use class parameters if not provided (paper values)
        if phi1 is None: phi1 = self.phi1  # 5
        if phi2 is None: phi2 = self.phi2  # 1
        if phi3 is None: phi3 = self.phi3  # 13 (FIXED: was 0.15)
        if phi4 is None: phi4 = self.phi4  # 0.25
        
        # reset the removal list to empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # choose a customer randomly from the clients using the random sample method
        # and update the self removal list
        self.removal = sample(self.clients, 1)
        chosen = self.removal[0]

        # create a similarity dict to contain all the relatedness between the chosen and the other customers
        similarity = {}

        # first traverse each route in the solution and check if the customer and the chosen one are in the same route
        # for each route in the solution
        for route in routes:
            # for each node in the route if the node is a client, check if the chosen one is also in
            # also check if they are the same node, if yes, nothing to operate
            for node in route:
                if node in self.clients and node != chosen:
                    # FIXED: Proper relatedness calculation
                    distance_term = phi1 * self.arcs[node, chosen]
                    time_term = phi2 * abs(self.ready_time[node] - self.ready_time[chosen])
                    demand_term = phi4 * abs(self.demand[node] - self.demand[chosen])
                    
                    # Route term: -phi3 if same route, +phi3 if different routes
                    if chosen in route and node in route:
                        route_term = -phi3  # Same route
                    else:
                        route_term = phi3   # Different routes
                    
                    similarity[node] = distance_term + time_term + route_term + demand_term

        if not similarity:
            return routes

        # sort the dict according to the increasing order, since we want to remove similar nodes
        sorted_customers = sorted(similarity, key=similarity.get)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.shaw_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        # SPEEDUP: Use list comprehension instead of deepcopy
        routes_removal = []
        for route in routes:
            new_route = [node for node in route if node not in self.removal]
            routes_removal.append(new_route)
        
        return routes_removal

    def shaw_removal_prev(self, routes, phi1=None, phi2=None, phi3=None, phi4=None):
        """SPEEDUP: Use optimized removal helper and avoid deepcopy. FIXED: Use paper's phi parameters"""
        if phi1 is None: phi1 = self.phi1  # 5
        if phi2 is None: phi2 = self.phi2  # 1  
        if phi3 is None: phi3 = self.phi3  # 13 (FIXED: was 0.15)
        if phi4 is None: phi4 = self.phi4  # 0.25
        
        # reset the removal list to empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # choose a customer randomly from the clients using the random sample method
        # and update the self removal list
        self.removal = sample(self.clients, 1)
        chosen = self.removal[0]

        # create a similarity dict to contain all the relatedness between the chosen and the other customers
        similarity = {}

        # first traverse each route in the solution and check if the customer and the chosen one are in the same route
        # for each route in the solution
        for route in routes:
            # for each node in the route if the node is a client, check if the chosen one is also in
            # also check if they are the same node, if yes, nothing to operate
            for node in route:
                if node in self.clients and node != chosen:
                    distance_term = phi1 * self.arcs[node, chosen]
                    time_term = phi2 * abs(self.ready_time[node] - self.ready_time[chosen])
                    demand_term = phi4 * abs(self.demand[node] - self.demand[chosen])
                    
                    if chosen in route and node in route:
                        route_term = -phi3
                    else:
                        route_term = phi3
                    
                    similarity[node] = distance_term + time_term + route_term + demand_term

        if not similarity:
            return routes

        # sort the dict according to the increasing order, since we want to remove similar nodes
        sorted_customers = sorted(similarity, key=similarity.get)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.shaw_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def shaw_removal_next(self, routes, phi1=None, phi2=None, phi3=None, phi4=None):
        """SPEEDUP: Use optimized removal helper and avoid deepcopy. FIXED: Use paper's phi parameters"""
        if phi1 is None: phi1 = self.phi1  # 5
        if phi2 is None: phi2 = self.phi2  # 1  
        if phi3 is None: phi3 = self.phi3  # 13 (FIXED: was 0.15)
        if phi4 is None: phi4 = self.phi4  # 0.25
        
        # reset the removal list to empty again
        self.reset_removal()
        # uniformly choose a gamma as the number of clients to be removed
        gamma = ceil(uniform(self.removal_lower, self.removal_upper))

        # choose a customer randomly from the clients using the random sample method
        # and update the self removal list
        self.removal = sample(self.clients, 1)
        chosen = self.removal[0]

        # create a similarity dict to contain all the relatedness between the chosen and the other customers
        similarity = {}

        # first traverse each route in the solution and check if the customer and the chosen one are in the same route
        # for each route in the solution
        for route in routes:
            # for each node in the route if the node is a client, check if the chosen one is also in
            # also check if they are the same node, if yes, nothing to operate
            for node in route:
                if node in self.clients and node != chosen:
                    distance_term = phi1 * self.arcs[node, chosen]
                    time_term = phi2 * abs(self.ready_time[node] - self.ready_time[chosen])
                    demand_term = phi4 * abs(self.demand[node] - self.demand[chosen])
                    
                    if chosen in route and node in route:
                        route_term = -phi3
                    else:
                        route_term = phi3
                    
                    similarity[node] = distance_term + time_term + route_term + demand_term

        if not similarity:
            return routes

        # sort the dict according to the increasing order, since we want to remove similar nodes
        sorted_customers = sorted(similarity, key=similarity.get)

        # start to update the removal list and remove the customers
        while len(self.removal) < gamma and len(self.removal) < len(sorted_customers):
            # generate a random (0, 1), and choose the indicated index, while check if this customer is in already
            random_num = random()
            index = min(floor((random_num ** self.shaw_removal_factor) * len(sorted_customers)), len(sorted_customers) - 1)
            # check if the customer corresponding the index is in the removal list or not
            if sorted_customers[index] in self.removal:
                continue
            else:
                self.removal.append(sorted_customers[index])

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def proximity_removal(self, routes):
        """
        A special case of shaw removal for distance
        """
        return self.shaw_removal(routes, phi1=1, phi2=0, phi3=0, phi4=0)

    def proximity_removal_prev(self, routes):
        return self.shaw_removal_prev(routes, phi1=1, phi2=0, phi3=0, phi4=0)

    def proximity_removal_next(self, routes):
        return self.shaw_removal_next(routes, phi1=1, phi2=0, phi3=0, phi4=0)

    def time_removal(self, routes):
        """
        A special case of shaw removal for time
        """
        return self.shaw_removal(routes, phi1=0, phi2=1, phi3=0, phi4=0)

    def time_removal_prev(self, routes):
        return self.shaw_removal_prev(routes, phi1=0, phi2=1, phi3=0, phi4=0)

    def time_removal_next(self, routes):
        return self.shaw_removal_next(routes, phi1=0, phi2=1, phi3=0, phi4=0)

    def demand_removal(self, routes):
        """
        A special case of shaw removal for demand
        """
        return self.shaw_removal(routes, phi1=0, phi2=0, phi3=0, phi4=1)

    def demand_removal_prev(self, routes):
        return self.shaw_removal_prev(routes, phi1=0, phi2=0, phi3=0, phi4=1)

    def demand_removal_next(self, routes):
        return self.shaw_removal_next(routes, phi1=0, phi2=0, phi3=0, phi4=1)

    def zone_removal(self, routes):
        """
        SPEEDUP: Avoid deepcopy
        This is the function to remove a bunch of customers in the same zone
        """
        # reset the removal list
        self.reset_removal()

        # find the bound of the all the graph (not only customers, but all nodes)
        x_lower = min(values[0] for location, values in self.locations.items())
        x_upper = max(values[0] for location, values in self.locations.items())
        y_lower = min(values[1] for location, values in self.locations.items())
        y_upper = max(values[1] for location, values in self.locations.items())

        # split into smaller zones based on the coordinates
        # first decide the increments
        x_increment = (ceil(x_upper) - floor(x_lower)) / self.increment
        y_increment = (ceil(y_upper) - floor(y_lower)) / self.increment

        zones = []

        for i in range(floor(x_lower), ceil(x_upper), ceil(x_increment)):
            for j in range(floor(y_lower), ceil(y_upper), ceil(y_increment)):
                zones.append((i, i + x_increment, j, j + y_increment))

        # randomly select a zone and remove the customers inside, if the zone has no customer, continue to next
        attempts = 0
        while not self.removal and attempts < 10:
            attempts += 1
            removal_zone = sample(zones, 1)

            for route in routes:
                for node in route:
                    if (
                            node in self.clients and removal_zone[0][0] <= self.locations[node][0] <= removal_zone[0][
                        1] and
                            removal_zone[0][2] <= self.locations[node][1] <= removal_zone[0][3]
                    ):
                        self.removal.append(node)

        # If no zone had customers, fall back to random removal
        if not self.removal:
            return self.random_removal(routes)

        # SPEEDUP: Use list comprehension instead of deepcopy
        routes_removal = []
        for route in routes:
            new_route = [node for node in route if node not in self.removal]
            routes_removal.append(new_route)
        
        return routes_removal

    def zone_removal_prev(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list
        self.reset_removal()

        # find the bound of the all the graph (not only customers, but all nodes)
        x_lower = min(values[0] for location, values in self.locations.items())
        x_upper = max(values[0] for location, values in self.locations.items())
        y_lower = min(values[1] for location, values in self.locations.items())
        y_upper = max(values[1] for location, values in self.locations.items())

        # split into smaller zones based on the coordinates
        # first decide the increments
        x_increment = (ceil(x_upper) - floor(x_lower)) / self.increment
        y_increment = (ceil(y_upper) - floor(y_lower)) / self.increment

        zones = []

        for i in range(floor(x_lower), ceil(x_upper), ceil(x_increment)):
            for j in range(floor(y_lower), ceil(y_upper), ceil(y_increment)):
                zones.append((i, i + x_increment, j, j + y_increment))

        # randomly select a zone and remove the customers inside, if the zone has no customer, continue to next
        attempts = 0
        while not self.removal and attempts < 10:
            attempts += 1
            removal_zone = sample(zones, 1)

            for route in routes:
                for node in route:
                    if (
                            node in self.clients and removal_zone[0][0] <= self.locations[node][0] <= removal_zone[0][
                        1] and
                            removal_zone[0][2] <= self.locations[node][1] <= removal_zone[0][3]
                    ):
                        self.removal.append(node)

        if not self.removal:
            return self.random_removal_prev(routes)

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def zone_removal_next(self, routes):
        """SPEEDUP: Use optimized removal helper"""
        # reset the removal list
        self.reset_removal()

        # find the bound of the all the graph (not only customers, but all nodes)
        x_lower = min(values[0] for location, values in self.locations.items())
        x_upper = max(values[0] for location, values in self.locations.items())
        y_lower = min(values[1] for location, values in self.locations.items())
        y_upper = max(values[1] for location, values in self.locations.items())

        # split into smaller zones based on the coordinates
        # first decide the increments
        x_increment = (ceil(x_upper) - floor(x_lower)) / self.increment
        y_increment = (ceil(y_upper) - floor(y_lower)) / self.increment

        zones = []

        for i in range(floor(x_lower), ceil(x_upper), ceil(x_increment)):
            for j in range(floor(y_lower), ceil(y_upper), ceil(y_increment)):
                zones.append((i, i + x_increment, j, j + y_increment))

        # randomly select a zone and remove the customers inside, if the zone has no customer, continue to next
        attempts = 0
        while not self.removal and attempts < 10:
            attempts += 1
            removal_zone = sample(zones, 1)

            for route in routes:
                for node in route:
                    if (
                            node in self.clients and removal_zone[0][0] <= self.locations[node][0] <= removal_zone[0][
                        1] and
                            removal_zone[0][2] <= self.locations[node][1] <= removal_zone[0][3]
                    ):
                        self.removal.append(node)

        if not self.removal:
            return self.random_removal_next(routes)

        return self._remove_nodes_optimized(routes, self.removal, include_preceding=True, include_succeeding=True)

    def random_route_removal_RRR(self, routes):
        """
        SPEEDUP: Avoid deepcopy
        This is the function to randomly remove a route
        FIXED: Make RRR never remove all routes
        """
        # reset the removal list
        self.reset_removal()

        # FIXED: Ensure we never remove all routes
        if len(routes) <= 1:
            return routes

        # get the omega, which is the number of routes to be removed
        omega = ceil(uniform(self.routes_number_lower * len(routes), self.mr * len(routes)))
        omega = min(omega, len(routes) - 1)  # FIXED: Never remove all routes (leave at least 1)
        
        # randomly choose omega routes and then remove them
        if omega > 0:
            routes_removed = sample(routes, omega)
        else:
            return routes

        # update the removal list of clients
        for route in routes_removed:
            for node in route:
                if node in self.clients:
                    self.removal.append(node)

        # SPEEDUP: Use list comprehension instead of deepcopy and remove
        routes_copy = [route for route in routes if route not in routes_removed]

        return routes_copy

    def greedy_route_removal_GRR(self, routes):
        """
        SPEEDUP: Avoid deepcopy
        FIXED: Added missing GRR as in paper + never remove all routes
        This is the function to greedy remove a route
        """
        # reset the removal list
        self.reset_removal()

        # FIXED: Ensure we never remove all routes
        if len(routes) <= 1:
            return routes

        # get the omega, which is the number of routes to be removed
        omega = ceil(uniform(self.routes_number_lower * len(routes), self.mr * len(routes)))
        omega = min(omega, len(routes) - 1)  # FIXED: Never remove all routes (leave at least 1)

        # sort the routes according to the increasing order of the number of clients
        sorted_routes = sorted(routes, key=lambda route: sum(node in self.clients for node in route))
        routes_removed = sorted_routes[:omega]

        # update the removal list of clients
        for route in routes_removed:
            for node in route:
                if node in self.clients:
                    self.removal.append(node)

        return sorted_routes[omega:]