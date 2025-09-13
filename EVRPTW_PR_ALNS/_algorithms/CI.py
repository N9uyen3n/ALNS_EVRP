from EVRPTW_PR_ALNS.mip_check import MIPCheck
from EVRPTW_PR_ALNS.helper_function import Helper
from EVRPTW_PR_ALNS._algorithms.SI import StationInsertion
import string
from random import sample
from math import ceil, floor


class CustomerInsertion:
    def __init__(self, parameters):
        self.parameters = parameters
        self.Q = self.parameters["Q"]
        self.depot_start = self.parameters["depot_start"]
        self.original_stations = self.parameters["original_stations"]
        self.clients = self.parameters["clients"]
        self.arcs = self.parameters["arcs"]
        self.h = self.parameters["h"]
        self.checker = MIPCheck(self.parameters)
        self.helper = Helper(self.parameters)
        self.SI = StationInsertion(self.parameters)
        self.locations = self.parameters["locations"]
        self.increment = 15
        self.route_cache = None  # Will be set by ALNS
        
        # OPTIMIZED: Top-K screening parameters based on instance size
        num_customers = len(self.clients)
        if num_customers >= 80:
            self.top_k_positions = 6  # Very aggressive screening for large instances
        elif num_customers >= 50:
            self.top_k_positions = 8
        elif num_customers >= 30:
            self.top_k_positions = 10
        else:
            self.top_k_positions = 15  # More thorough for small instances

    def set_route_cache(self, route_cache):
        """OPTIMIZED: Set shared route cache for ultra-fast operations."""
        self.route_cache = route_cache

    def _ensure_routes_not_empty(self, routes):
        """Guard all insertions to seed routes if empty."""
        if not routes or len(routes) == 0:
            return [["D0", "D0_end"]]
        return routes

    def _get_top_k_insertion_positions(self, customer, route, k=None):
        """
        OPTIMIZED: Get top-K insertion positions ranked by travel delta.
        This is the single biggest performance improvement for large instances.
        """
        if k is None:
            k = self.top_k_positions
        
        if len(route) <= 2:
            return [1] if len(route) == 2 else []
        
        # Calculate travel deltas for all positions
        position_deltas = []
        for pos in range(1, len(route)):
            if self.route_cache:
                delta = self.route_cache.travel_delta(route, pos, customer)
            else:
                # Fallback calculation
                prev_node = route[pos-1] 
                next_node = route[pos]
                delta = (self.arcs[prev_node, customer] + 
                        self.arcs[customer, next_node] - 
                        self.arcs[prev_node, next_node])
            position_deltas.append((pos, delta))
        
        # Sort by travel delta and return top-k positions
        position_deltas.sort(key=lambda x: x[1])
        top_positions = [pos for pos, delta in position_deltas[:k]]
        return top_positions

    def _quick_feasibility_filters(self, customer, route, position):
        """
        OPTIMIZED: Fast feasibility screening without full route breakdown.
        Returns (passes_filters, reason) tuple.
        """
        # Basic bounds checks
        if position <= 0 or position >= len(route):
            return False, "invalid_position"
        
        # Cargo check - fast and eliminates many candidates early
        total_demand = sum(self.parameters["demand"].get(node, 0) 
                          for node in route if node in self.clients)
        total_demand += self.parameters["demand"].get(customer, 0)
        if total_demand > self.parameters["C"]:
            return False, "cargo_exceeded"
        
        # Time window bounds check - approximate but very fast
        prev_node = route[position-1]
        next_node = route[position]
        
        # Conservative travel time estimate
        min_travel_time = (self.arcs[prev_node, customer] + 
                          self.arcs[customer, next_node])
        customer_ready = self.parameters["ready_time"][customer]
        customer_due = self.parameters["due_date"][customer]
        
        # Very rough time window feasibility
        if customer_due < customer_ready + min_travel_time:
            return False, "time_window_impossible"
        
        return True, "passed"

    def _test_insertion_with_repair(self, customer, route, position):
        """
        OPTIMIZED: Test insertion at position with station repair if needed.
        Returns (route, cost) or (None, inf) if infeasible.
        """
        # Create candidate route
        test_route = route[:position] + [customer] + route[position:]
        
        # Quick feasibility screening first
        passes, reason = self._quick_feasibility_filters(customer, route, position)
        if not passes:
            return None, float('inf')
        
        # Check basic constraints
        if not (self.helper.cargo_check(test_route) and 
                (self.route_cache.is_feasible_cached(test_route) if self.route_cache 
                 else self.checker.time(test_route))):
            return None, float('inf')
        
        # Energy check and repair if needed
        energy_feasible = (self.route_cache.is_feasible_cached(test_route) if self.route_cache 
                          else self.checker.energy(test_route))
        if not energy_feasible:
            test_route = self.SI.supplement_station_insertion(test_route)
        
        # Final feasibility check
        final_feasible = (self.route_cache.is_feasible_cached(test_route) if self.route_cache 
                         else self.helper.feasible_route(test_route))
        if not final_feasible:
            return None, float('inf')
        
        # Calculate cost
        cost = (self.route_cache.fast_route_cost(test_route) if self.route_cache 
                else self.checker.route_objective_time(test_route))
        
        return test_route, cost

    def _get_best_insertion_option_fast(self, customer, routes, include_new_route=True):
        """
        OPTIMIZED: Fast best insertion using top-K screening and quick filters.
        This is the core optimization that provides massive speedup.
        """
        best_total_cost = float("inf")
        best_route_idx = -1
        best_position = -1
        best_modified_routes = None

        # Option 1: Try inserting in existing routes with top-K screening
        for route_idx, route in enumerate(routes):
            if len(route) <= 2:
                continue
                
            # Get top-K positions ranked by travel delta
            top_positions = self._get_top_k_insertion_positions(customer, route)
            
            # Test only top-K positions
            for pos in top_positions:
                test_route, cost = self._test_insertion_with_repair(customer, route, pos)
                if test_route is None:
                    continue
                
                # Calculate total solution cost
                test_routes = routes[:]
                test_routes[route_idx] = test_route
                
                if self.route_cache:
                    total_cost = sum(self.route_cache.fast_route_cost(r) for r in test_routes)
                else:
                    total_cost = sum(self.checker.route_objective_time(r) for r in test_routes)
                
                if total_cost < best_total_cost:
                    best_total_cost = total_cost
                    best_route_idx = route_idx
                    best_position = pos
                    best_modified_routes = test_routes
                    break  # First feasible in top-K is often good enough

        # Option 2: Try creating new route (if enabled)
        if include_new_route:
            new_route = ["D0", customer, "D0_end"]
            
            # Check cargo constraint quickly
            if self.parameters["demand"][customer] <= self.parameters["C"]:
                # Repair new route if needed
                if not (self.route_cache.is_feasible_cached(new_route) if self.route_cache 
                       else self.checker.energy(new_route)):
                    new_route = self.SI.supplement_station_insertion(new_route)
                
                # Check feasibility
                final_feasible = (self.route_cache.is_feasible_cached(new_route) if self.route_cache 
                                 else self.helper.feasible_route(new_route))
                if final_feasible:
                    # Calculate total solution cost with new route
                    test_routes = routes + [new_route]
                    
                    if self.route_cache:
                        total_cost = sum(self.route_cache.fast_route_cost(r) for r in test_routes)
                    else:
                        total_cost = sum(self.checker.route_objective_time(r) for r in test_routes)
                    
                    if total_cost < best_total_cost:
                        best_total_cost = total_cost
                        best_route_idx = -1  # Signal to create new route
                        best_position = -1
                        best_modified_routes = test_routes

        return best_route_idx, best_position, best_total_cost, best_modified_routes

    def greedy_customer_insertion(self, routes, removal):
        """
        OPTIMIZED: Ultra-fast greedy insertion with top-K screening.
        """
        routes = self._ensure_routes_not_empty(routes)
        removal = removal[:]
        
        while removal:
            best_customer = None
            best_total_cost = float("inf")
            best_modified_routes = None
            
            # For each unassigned customer, find the best insertion option
            for customer in removal:
                route_idx, position, total_cost, modified_routes = self._get_best_insertion_option_fast(
                    customer, routes, include_new_route=True
                )
                
                if total_cost < best_total_cost:
                    best_total_cost = total_cost
                    best_customer = customer
                    best_modified_routes = modified_routes
            
            # Apply the best insertion found
            if best_customer is not None and best_modified_routes is not None:
                routes = best_modified_routes
                removal.remove(best_customer)
            else:
                # If no feasible insertion found, force create new route
                if removal:
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
                else:
                    break

        return routes

    def regret_customer_insertion_2(self, routes, removal, k=2):
        """
        OPTIMIZED: Ultra-fast regret-2 insertion with top-K screening.
        """
        routes = self._ensure_routes_not_empty(routes)
        removal = removal[:]

        while removal:
            customer_regrets = {}
            
            for customer in removal:
                insertion_costs = []
                
                # Find best insertion options (limited search for speed)
                best_cost = float("inf")
                second_best_cost = float("inf")
                
                # Check existing routes with top-K screening
                for route_idx, route in enumerate(routes):
                    if len(route) <= 2:
                        continue
                    
                    # Get only top-3 positions for regret (even more aggressive)
                    top_positions = self._get_top_k_insertion_positions(customer, route, k=3)
                    
                    for pos in top_positions:
                        test_route, cost = self._test_insertion_with_repair(customer, route, pos)
                        if test_route is None:
                            continue
                        
                        # Calculate total cost for this insertion
                        test_routes = routes[:]
                        test_routes[route_idx] = test_route
                        
                        if self.route_cache:
                            total_cost = sum(self.route_cache.fast_route_cost(r) for r in test_routes)
                        else:
                            total_cost = sum(self.checker.route_objective_time(r) for r in test_routes)
                        
                        if total_cost < best_cost:
                            second_best_cost = best_cost
                            best_cost = total_cost
                        elif total_cost < second_best_cost:
                            second_best_cost = total_cost
                        
                        # Early termination if we have enough options
                        if second_best_cost < float("inf"):
                            break
                    
                    if second_best_cost < float("inf"):
                        break  # Stop after finding good options in first promising route
                
                # Check new route option
                new_route = ["D0", customer, "D0_end"]
                if self.parameters["demand"][customer] <= self.parameters["C"]:
                    if not (self.route_cache.is_feasible_cached(new_route) if self.route_cache 
                           else self.checker.energy(new_route)):
                        new_route = self.SI.supplement_station_insertion(new_route)
                    
                    if (self.route_cache.is_feasible_cached(new_route) if self.route_cache 
                        else self.helper.feasible_route(new_route)):
                        test_routes = routes + [new_route]
                        
                        if self.route_cache:
                            new_route_cost = sum(self.route_cache.fast_route_cost(r) for r in test_routes)
                        else:
                            new_route_cost = sum(self.checker.route_objective_time(r) for r in test_routes)
                        
                        if new_route_cost < best_cost:
                            second_best_cost = best_cost
                            best_cost = new_route_cost
                        elif new_route_cost < second_best_cost:
                            second_best_cost = new_route_cost
                
                # Calculate regret (difference between second-best and best)
                if second_best_cost < float("inf") and best_cost < float("inf"):
                    regret = second_best_cost - best_cost
                    customer_regrets[customer] = (regret, best_cost)

            # Insert customer with highest regret
            if customer_regrets:
                best_customer = max(customer_regrets.keys(), 
                                  key=lambda c: customer_regrets[c][0])
                
                # Execute best insertion for this customer
                route_idx, position, total_cost, modified_routes = self._get_best_insertion_option_fast(
                    best_customer, routes, include_new_route=True
                )
                
                if modified_routes is not None:
                    routes = modified_routes
                    removal.remove(best_customer)
                else:
                    # Fallback
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
            else:
                # No feasible regret insertions, fallback
                if removal:
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
                else:
                    break

        return routes

    def regret_customer_insertion_3(self, routes, removal, k=3):
        """
        OPTIMIZED: Ultra-fast regret-3 insertion with top-K screening.
        """
        routes = self._ensure_routes_not_empty(routes)
        removal = removal[:]

        while removal:
            customer_regrets = {}
            
            for customer in removal:
                costs = []
                
                # Collect insertion costs with very aggressive screening
                for route_idx, route in enumerate(routes):
                    if len(route) <= 2 or len(costs) >= 4:  # Stop early if we have enough
                        continue
                    
                    # Even more aggressive: only top-2 positions for regret-3
                    top_positions = self._get_top_k_insertion_positions(customer, route, k=2)
                    
                    for pos in top_positions:
                        if len(costs) >= 4:  # Enough samples
                            break
                        
                        test_route, cost = self._test_insertion_with_repair(customer, route, pos)
                        if test_route is None:
                            continue
                        
                        test_routes = routes[:]
                        test_routes[route_idx] = test_route
                        
                        if self.route_cache:
                            total_cost = sum(self.route_cache.fast_route_cost(r) for r in test_routes)
                        else:
                            total_cost = sum(self.checker.route_objective_time(r) for r in test_routes)
                        
                        costs.append(total_cost)
                
                # Add new route option
                if len(costs) < 4:  # Only if we don't have enough options yet
                    new_route = ["D0", customer, "D0_end"]
                    if self.parameters["demand"][customer] <= self.parameters["C"]:
                        if not (self.route_cache.is_feasible_cached(new_route) if self.route_cache 
                               else self.checker.energy(new_route)):
                            new_route = self.SI.supplement_station_insertion(new_route)
                        
                        if (self.route_cache.is_feasible_cached(new_route) if self.route_cache 
                            else self.helper.feasible_route(new_route)):
                            test_routes = routes + [new_route]
                            
                            if self.route_cache:
                                new_cost = sum(self.route_cache.fast_route_cost(r) for r in test_routes)
                            else:
                                new_cost = sum(self.checker.route_objective_time(r) for r in test_routes)
                            
                            costs.append(new_cost)
                
                # Calculate regret using available options
                if len(costs) >= k:
                    costs.sort()
                    regret = costs[k-1] - costs[0]
                    customer_regrets[customer] = (regret, costs[0])
                elif len(costs) >= 2:
                    costs.sort()
                    regret = costs[1] - costs[0]
                    customer_regrets[customer] = (regret, costs[0])

            # Insert customer with highest regret
            if customer_regrets:
                best_customer = max(customer_regrets.keys(), 
                                  key=lambda c: customer_regrets[c][0])
                
                route_idx, position, total_cost, modified_routes = self._get_best_insertion_option_fast(
                    best_customer, routes, include_new_route=True
                )
                
                if modified_routes is not None:
                    routes = modified_routes
                    removal.remove(best_customer)
                else:
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
            else:
                if removal:
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
                else:
                    break

        return routes

    def time_based_insertion(self, routes, removal):
        """
        OPTIMIZED: Fast time-based insertion using top-K screening.
        """
        routes = self._ensure_routes_not_empty(routes)
        removal = removal[:]
        
        while removal:
            best_customer = None
            best_total_cost = float("inf")
            best_modified_routes = None
            
            for customer in removal:
                route_idx, position, total_cost, modified_routes = self._get_best_insertion_option_fast(
                    customer, routes, include_new_route=True
                )
                
                if total_cost < best_total_cost:
                    best_total_cost = total_cost
                    best_customer = customer
                    best_modified_routes = modified_routes
            
            if best_customer is not None and best_modified_routes is not None:
                routes = best_modified_routes
                removal.remove(best_customer)
            else:
                if removal:
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
                else:
                    break
        
        return routes

    def zone_insertion(self, routes, removal):
        """
        OPTIMIZED: Fast zone insertion using top-K screening.
        """
        routes = self._ensure_routes_not_empty(routes)
        removal = removal[:]
        
        # Define zone boundaries
        x_lower = min(values[0] for location, values in self.locations.items())
        x_upper = max(values[0] for location, values in self.locations.items())
        y_lower = min(values[1] for location, values in self.locations.items())
        y_upper = max(values[1] for location, values in self.locations.items())

        # Split into zones
        x_increment = (ceil(x_upper) - floor(x_lower)) / self.increment
        y_increment = (ceil(y_upper) - floor(y_lower)) / self.increment

        zones = []
        for i in range(floor(x_lower), ceil(x_upper), ceil(x_increment)):
            for j in range(floor(y_lower), ceil(y_upper), ceil(y_increment)):
                zones.append((i, i + x_increment, j, j + y_increment))

        while removal:
            # Group customers by zones
            zone_customers = {}
            for zone in zones:
                zone_customers[zone] = []
                for client in removal:
                    if (zone[0] <= self.locations[client][0] <= zone[1] and
                        zone[2] <= self.locations[client][1] <= zone[3]):
                        zone_customers[zone].append(client)
            
            # Remove empty zones
            zone_customers = {k: v for k, v in zone_customers.items() if v}
            
            if not zone_customers:
                # Fallback to fast greedy
                return self.greedy_customer_insertion(routes, removal)
            
            # Select a random zone with customers
            selected_zone = sample(list(zone_customers.keys()), 1)[0]
            zone_clients = zone_customers[selected_zone]
            
            # Insert customers from selected zone using fast logic
            inserted_any = False
            for customer in zone_clients[:]:
                route_idx, position, total_cost, modified_routes = self._get_best_insertion_option_fast(
                    customer, routes, include_new_route=True
                )
                
                if modified_routes is not None:
                    routes = modified_routes
                    removal.remove(customer)
                    zone_clients.remove(customer)
                    inserted_any = True
                    break  # Move to next zone after successful insertion
            
            if not inserted_any:
                if removal:
                    forced_route = self.SI.supplement_station_insertion(["D0", removal[0], "D0_end"])
                    routes.append(forced_route)
                    removal.remove(removal[0])
                else:
                    break
        
        return routes