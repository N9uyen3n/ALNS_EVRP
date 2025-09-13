from EVRPTW_PR_ALNS.file_reader import get_parameters, get_parameters_montoya_xml
from EVRPTW_PR_ALNS.helper_function import Helper
from EVRPTW_PR_ALNS.Initial import Heuristic
from EVRPTW_PR_ALNS._algorithms.CR import CustomerRemoval
from EVRPTW_PR_ALNS._algorithms.CI import CustomerInsertion
from EVRPTW_PR_ALNS._algorithms.SR import StationRemoval
from EVRPTW_PR_ALNS._algorithms.SI import StationInsertion
from random import random, choices, randint, sample
from math import log, exp, ceil, floor
from time import time
from collections import defaultdict
import hashlib


class SmartRoutePool:
    """Enhanced route pool with adaptive sizing based on instance size."""
    
    def __init__(self, num_customers=25, max_pool_size=None, max_per_signature=None):
        # OPTIMIZED: Tighter caps for large instances
        if num_customers >= 30:
            self.max_pool_size     = 300 if num_customers <= 30 else 450
            self.max_per_signature = 6
            self.min_improve_ratio = 0.003  # Only keep columns ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â°Ãƒâ€šÃ‚Â¥0.3% better
        else:
            self.max_pool_size = max_pool_size or 1000
            self.max_per_signature = max_per_signature or 10
            self.min_improve_ratio = 0.001  # More lenient for smaller instances
        
        self.routes = {}  # {route_hash: route_data}
        self.route_counter = 0
        self.customer_signatures = defaultdict(list)  # {customer_set_hash: [route_hashes]}
    
    def _route_hash(self, route):
        """Create hash for route identification."""
        return hashlib.md5(str(tuple(route)).encode()).hexdigest()[:12]
    
    def _customer_signature(self, customers):
        """Create signature for customer set."""
        return hashlib.md5(str(tuple(sorted(customers))).encode()).hexdigest()[:8]
    
    def _get_customers(self, route, clients_set):
        """Extract customer nodes from route."""
        return frozenset(node for node in route if node in clients_set)
    
    def _is_dominated(self, new_cost, new_customers, existing_routes):
        """Check if new route is dominated by existing routes with same customers."""
        best_existing_cost = float('inf')
        for route_hash in existing_routes:
            if route_hash in self.routes:
                existing = self.routes[route_hash]
                if existing['customers'] == new_customers and existing['feasible']:
                    best_existing_cost = min(best_existing_cost, existing['cost'])
        
        # Only add if significantly better than existing routes
        if best_existing_cost != float('inf'):
            improvement_ratio = (best_existing_cost - new_cost) / best_existing_cost
            return improvement_ratio < self.min_improve_ratio
        return False
    
    def _prune_signature_group(self, signature):
        """Keep only best routes for a customer signature."""
        route_hashes = self.customer_signatures[signature]
        if len(route_hashes) <= self.max_per_signature:
            return
        
        # Sort by cost and keep best ones
        valid_routes = [(h, self.routes[h]) for h in route_hashes if h in self.routes]
        valid_routes.sort(key=lambda x: x[1]['cost'])
        
        # Remove excess routes
        to_remove = valid_routes[self.max_per_signature:]
        for route_hash, _ in to_remove:
            self.routes.pop(route_hash, None)
            route_hashes.remove(route_hash)
    
    def _global_prune(self):
        """Prune pool to max size by removing worst routes."""
        if len(self.routes) <= self.max_pool_size:
            return
        
        # Sort all routes by cost
        all_routes = list(self.routes.items())
        all_routes.sort(key=lambda x: x[1]['cost'])
        
        # Keep best routes
        to_keep = all_routes[:self.max_pool_size]
        new_routes = dict(to_keep)
        
        # Update customer signatures
        old_hashes = set(self.routes.keys())
        new_hashes = set(new_routes.keys())
        removed_hashes = old_hashes - new_hashes
        
        for signature in self.customer_signatures:
            self.customer_signatures[signature] = [
                h for h in self.customer_signatures[signature] 
                if h not in removed_hashes
            ]
        
        self.routes = new_routes
    
    def add_route(self, route, cost, customers, feasible=True):
        """Add route with smart deduplication and dominance checking."""
        route_hash = self._route_hash(route)
        
        # Skip if already exists
        if route_hash in self.routes:
            return False
        
        signature = self._customer_signature(customers)
        existing_routes = self.customer_signatures[signature]
        
        # Skip if dominated
        if self._is_dominated(cost, customers, existing_routes):
            return False
        
        # Add route
        self.route_counter += 1
        self.routes[route_hash] = {
            'id': self.route_counter,
            'route': route[:],
            'cost': cost,
            'customers': customers,
            'feasible': feasible,
            'hash': route_hash
        }
        
        # Update signature tracking
        self.customer_signatures[signature].append(route_hash)
        
        # Remove dominated routes with same customers
        dominated = []
        for existing_hash in existing_routes[:-1]:  # Exclude the just-added one
            if existing_hash in self.routes:
                existing = self.routes[existing_hash]
                if (existing['customers'] == customers and 
                    existing['cost'] >= cost and feasible):
                    dominated.append(existing_hash)
        
        for dominated_hash in dominated:
            self.routes.pop(dominated_hash, None)
            self.customer_signatures[signature].remove(dominated_hash)
        
        # Prune signature group
        self._prune_signature_group(signature)
        
        # Global pruning if needed
        if len(self.routes) > self.max_pool_size * 1.1:
            self._global_prune()
        
        return True
    
    def get_route_data(self):
        """Return data for set partitioning MIP."""
        route_ids = []
        costs = {}
        cover = {}
        
        for route_hash, data in self.routes.items():
            if data['feasible']:
                route_id = data['id']
                route_ids.append(route_id)
                costs[route_id] = data['cost']
                cover[route_id] = data['customers']
        
        return route_ids, costs, cover
    
    def get_route_by_id(self, route_id):
        """Get route by ID."""
        for data in self.routes.values():
            if data['id'] == route_id:
                return data['route']
        return None
    
    def size(self):
        return len(self.routes)


class FastMIPSolver:
    """Fast MIP solver using only Gurobi with aggressive time limits and heuristics."""
    
    def __init__(self):
        self.solver = "gurobi"
        
    def solve(self, route_ids, costs, cover, customers, max_vehicles=None, time_limit=5):
        """Fast MIP solve with short time limits using Gurobi only."""
        if not route_ids:
            return {}, 0, float('inf')
            
        try:
            return self._solve_gurobi_fast(route_ids, costs, cover, customers, max_vehicles, time_limit)
        except Exception as e:
            print(f"Warning: MIP solver failed: {e}")
            return {}, 0, float('inf')
    
    def _solve_gurobi_fast(self, route_ids, costs, cover, customers, max_vehicles, time_limit):
        """Fast Gurobi solve with heuristics and short time limit."""
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError:
            print("Gurobi not available")
            return {}, 0, float('inf')
        
        try:
            model = gp.Model("EVRP_Fast")
            model.setParam('OutputFlag', 0)
            model.setParam('TimeLimit', time_limit)
            model.setParam('MIPGap', 0.02)  # 2% gap tolerance
            model.setParam('Heuristics', 0.8)  # Aggressive heuristics
            model.setParam('Presolve', 2)  # Aggressive presolve
            
            # Variables
            x = {r: model.addVar(vtype=GRB.BINARY, name=f"x_{r}") for r in route_ids}
            
            # Minimize cost
            model.setObjective(gp.quicksum(costs[r] * x[r] for r in route_ids), GRB.MINIMIZE)
            
            # Coverage constraints
            for customer in customers:
                covering_routes = [r for r in route_ids if customer in cover[r]]
                if covering_routes:
                    model.addConstr(gp.quicksum(x[r] for r in covering_routes) == 1)
            
            # Vehicle limit
            if max_vehicles:
                model.addConstr(gp.quicksum(x[r] for r in route_ids) <= max_vehicles)
            
            model.optimize()
            
            if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
                selected = {r: int(x[r].x > 0.5) for r in route_ids}
                num_vehicles = sum(selected.values())
                objective_value = model.objVal if model.status == GRB.OPTIMAL else sum(costs[r] * selected[r] for r in route_ids)
                return selected, num_vehicles, objective_value
            else:
                return {}, 0, float('inf')
                
        except Exception as e:
            print(f"Gurobi error: {e}")
            return {}, 0, float('inf')


class VNDOperators:
    """Variable Neighborhood Descent operators for route improvement."""
    
    def __init__(self, helper):
        self.helper = helper
        self._cost_cache = None
        self._checker = None
        
    def attach_cost_cache(self, cache, checker):
        """OPTIMIZED: Share cost cache with ALNS"""
        self._cost_cache = cache
        self._checker = checker
        
    def two_opt(self, route):
        """2-opt improvement for a single route."""
        if len(route) <= 4:  # Need at least D0-c1-c2-D0_end
            return route
        
        best_route = route[:]
        best_cost = self._route_cost(route)
        improved = True
        
        while improved:
            improved = False
            for i in range(1, len(route) - 2):
                for j in range(i + 1, len(route) - 1):
                    # Create 2-opt swap
                    new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
                    
                    if self.helper.feasible_route(new_route):
                        new_cost = self._route_cost(new_route)
                        if new_cost < best_cost:
                            best_route = new_route[:]
                            best_cost = new_cost
                            route = new_route[:]
                            improved = True
                            break
                if improved:
                    break
        
        return best_route
    
    def relocate(self, route):
        """Relocate single customer to best position."""
        if len(route) <= 3:
            return route
        
        best_route = route[:]
        best_cost = self._route_cost(route)
        
        # Try relocating each customer
        for i in range(1, len(route) - 1):
            customer = route[i]
            # Remove customer
            temp_route = route[:i] + route[i+1:]
            
            # Try inserting at each position
            for j in range(1, len(temp_route)):
                new_route = temp_route[:j] + [customer] + temp_route[j:]
                
                if self.helper.feasible_route(new_route):
                    new_cost = self._route_cost(new_route)
                    if new_cost < best_cost:
                        best_route = new_route[:]
                        best_cost = new_cost
        
        return best_route
    
    def or_opt(self, route, segment_size=2):
        """Or-opt: relocate segment of customers."""
        if len(route) <= 3 + segment_size:
            return route
        
        best_route = route[:]
        best_cost = self._route_cost(route)
        
        # Try relocating segments
        for i in range(1, len(route) - segment_size):
            segment = route[i:i+segment_size]
            # Remove segment
            temp_route = route[:i] + route[i+segment_size:]
            
            # Try inserting segment at each position
            for j in range(1, len(temp_route)):
                new_route = temp_route[:j] + segment + temp_route[j:]
                
                if self.helper.feasible_route(new_route):
                    new_cost = self._route_cost(new_route)
                    if new_cost < best_cost:
                        best_route = new_route[:]
                        best_cost = new_cost
        
        return best_route
    
    def _route_cost(self, route):
        """OPTIMIZED: Use shared cost cache if available."""
        if self._cost_cache is not None and self._checker is not None:
            key = tuple(route)
            if key not in self._cost_cache:
                bd = self._checker.route_breakdown(route)
                self._cost_cache[key] = (bd["travel"] + bd["charge"]) if bd["feasible"] else float("inf")
            return self._cost_cache[key]
        else:
            # Fallback to MIPCheck directly
            from EVRPTW_PR_ALNS.mip_check import MIPCheck
            if not hasattr(self, '_fallback_checker'):
                self._fallback_checker = MIPCheck(self.helper.parameters)
            bd = self._fallback_checker.route_breakdown(route)
            return (bd["travel"] + bd["charge"]) if bd["feasible"] else float("inf")
    
    def vnd_single_route(self, route):
        """VND on single route with multiple operators."""
        current_route = route[:]
        
        # Apply operators in sequence
        current_route = self.relocate(current_route)
        current_route = self.two_opt(current_route)
        current_route = self.or_opt(current_route, 2)
        
        return current_route


class BetterChargingStrategy:
    """FIXED: Real charging optimization that prefers fast stations and allows strategic over-charging."""
    
    def __init__(self, parameters, helper):
        self.parameters = parameters
        self.helper = helper
        self.Q = parameters["Q"]
        self.stations_set = set(parameters.get("stations", []))
        self.original_stations = set(parameters.get("original_stations", []))
        self.arcs = parameters["arcs"]
        
        # Charging profiles and station types
        self.cs_profiles = parameters.get("cs_profiles", {})
        self.station_type = parameters.get("station_type", {})
        self.pl_time_between = parameters.get("pl_time_between")
        
        # Create MIPCheck for cost calculations
        from EVRPTW_PR_ALNS.mip_check import MIPCheck
        self.checker = MIPCheck(parameters)
        
    def _charging_time_at_station(self, station_name, e_from, e_to):
        """Calculate charging time at a station from e_from to e_to."""
        if e_to <= e_from:
            return 0.0
        
        stype = self.station_type.get(station_name, "fast").lower()
        prof = self.cs_profiles.get(stype, [(0.0, 0.0), (self.Q, self.Q * self.parameters["g"])])
        
        if self.pl_time_between:
            return self.pl_time_between(prof, e_from, e_to)
        else:
            # Fallback to linear charging
            return (e_to - e_from) * self.parameters["g"]
    
    def _is_fast_station(self, station_name):
        """Check if station is fast charging."""
        stype = self.station_type.get(station_name, "fast").lower()
        return stype == "fast"
    
    def _get_next_stations(self, route, station_idx, max_look_ahead=3):
        """Get next stations in route within max_look_ahead positions."""
        next_stations = []
        for i in range(station_idx + 1, min(len(route), station_idx + 1 + max_look_ahead)):
            if route[i] in self.original_stations:
                next_stations.append((i, route[i]))
        return next_stations
    
    def _calculate_energy_to_position(self, route, from_idx, to_idx):
        """Calculate energy consumption from position from_idx to to_idx."""
        total_energy = 0.0
        for i in range(from_idx, to_idx):
            if i + 1 < len(route):
                total_energy += self.checker.get_energy_consumption(route[i], route[i + 1])
        return total_energy
    
    def _evaluate_charging_scenario(self, route, station_idx, charge_level):
        """Evaluate a charging scenario and return total time impact."""
        if not self.helper.feasible_route(route):
            return float('inf')
        
        # Calculate route breakdown for time analysis
        breakdown = self.checker.route_breakdown(route)
        if not breakdown["feasible"]:
            return float('inf')
            
        return breakdown["travel"] + breakdown["charge"]
    
    def optimize_route_charging(self, route):
        """
        FIXED: Real charging optimization - prefer over-charging at fast stations to skip slow ones.
        Allows carrying energy beyond 'just enough' when it reduces total time.
        """
        if not self.helper.feasible_route(route):
            return route
        
        if len(route) <= 2:
            return route
            
        improved_route = route[:]
        max_iterations = 3  # Avoid infinite loops
        
        for iteration in range(max_iterations):
            route_improved = False
            
            # Find all charging stations in route
            for i, node in enumerate(improved_route):
                if node not in self.original_stations or i == 0 or i == len(improved_route) - 1:
                    continue
                
                # Get current charging scenario (baseline)
                baseline_cost = self._evaluate_charging_scenario(improved_route, i, 0)
                if baseline_cost == float('inf'):
                    continue
                
                best_scenario = improved_route[:]
                best_cost = baseline_cost
                
                # Scenario 1: Charge to full if at fast station with slow stations ahead
                if self._is_fast_station(node):
                    next_stations = self._get_next_stations(improved_route, i, max_look_ahead=3)
                    slow_stations_ahead = [ns for idx, ns in next_stations if not self._is_fast_station(ns)]
                    
                    if slow_stations_ahead:
                        # Try removing the first slow station and charging to full here
                        for slow_idx, slow_station in [(idx, ns) for idx, ns in next_stations if not self._is_fast_station(ns)][:1]:
                            test_route = improved_route[:]
                            # Remove the slow station
                            test_route.pop(slow_idx)
                            
                            if self.helper.feasible_route(test_route):
                                test_cost = self._evaluate_charging_scenario(test_route, i, self.Q)
                                if test_cost < best_cost:
                                    best_scenario = test_route
                                    best_cost = test_cost
                                    route_improved = True
                
                # Scenario 2: Skip multiple slow stations if possible
                next_stations = self._get_next_stations(improved_route, i, max_look_ahead=2)
                if len(next_stations) >= 2:
                    # Try skipping next station if both are slow and current is fast
                    next_idx, next_station = next_stations[0]
                    if self._is_fast_station(node) and not self._is_fast_station(next_station):
                        test_route = improved_route[:]
                        test_route.pop(next_idx)
                        
                        if self.helper.feasible_route(test_route):
                            test_cost = self._evaluate_charging_scenario(test_route, i, 0)
                            if test_cost < best_cost:
                                best_scenario = test_route
                                best_cost = test_cost
                                route_improved = True
                
                # Scenario 3: Strategic over-charging to reduce future detours
                # Calculate energy to reach end of route from current position
                energy_to_end = self._calculate_energy_to_position(improved_route, i, len(improved_route) - 1)
                if energy_to_end < self.Q and self._is_fast_station(node):
                    # If we can reach the end with strategic charging, try removing later stations
                    stations_after = [(idx, st) for idx, st in enumerate(improved_route[i+1:], i+1) 
                                     if st in self.original_stations]
                    
                    for remove_idx, station_to_remove in stations_after[:2]:  # Try removing up to 2 stations
                        test_route = improved_route[:]
                        test_route.pop(remove_idx)
                        
                        if self.helper.feasible_route(test_route):
                            test_cost = self._evaluate_charging_scenario(test_route, i, 0)
                            if test_cost < best_cost:
                                best_scenario = test_route
                                best_cost = test_cost
                                route_improved = True
                
                improved_route = best_scenario
                if route_improved:
                    break  # Re-evaluate from the beginning after improvement
            
            if not route_improved:
                break  # No more improvements found
        
        # Final feasibility check
        if self.helper.feasible_route(improved_route):
            return improved_route
        else:
            return route


class ALNS:
    def __init__(self, file: str, wireless_coverage: str = "none", num_dummy_stations: int = 2):
        """Enhanced ALNS with Montoya ILS+HC integration."""
        
        # Load parameters
        if file.lower().endswith(".xml"):
            self.parameters = get_parameters_montoya_xml(file, num=0)
        else:
            self.parameters = get_parameters(file, num=num_dummy_stations, wireless_coverage=wireless_coverage)
        
        # Core components
        self.helper = Helper(self.parameters)
        self.cr = CustomerRemoval(self.parameters)
        self.ci = CustomerInsertion(self.parameters)
        self.sr = StationRemoval(self.parameters)
        self.si = StationInsertion(self.parameters)
        self.initial = Heuristic(self.parameters)
        self.wireless_coverage = wireless_coverage
        self.clients_set = set(self.parameters["clients"])
        
        # Enhanced components with adaptive sizing
        num_customers = len(self.parameters["clients"])
        self.route_pool = SmartRoutePool(num_customers=num_customers)
        self.mip_solver = FastMIPSolver()
        self.vnd = VNDOperators(self.helper)
        self.charging_strategy = BetterChargingStrategy(self.parameters, self.helper)
        
        # OPTIMIZED: Shared cost calculation using single MIPCheck instance
        from EVRPTW_PR_ALNS.mip_check import MIPCheck
        self._cost_checker = MIPCheck(self.parameters)
        self._cost_cache = {}
        
        # Share cost cache with VND
        self.vnd.attach_cost_cache(self._cost_cache, self._cost_checker)
        
        # OPTIMIZED: Adaptive MIP parameters based on instance size
        self._pool_size_at_last_mip = 0
        if num_customers <= 15:
            self.mip_time_limit = 2
            self.final_mip_time_limit = 8
            self.vnd_frequency = 60
            self.min_pool_change_for_mip = 10000  # FIXED: Effectively disable mid-run MIP
        elif num_customers <= 30:
            self.mip_time_limit = 3
            self.final_mip_time_limit = 12
            self.vnd_frequency = 120
            self.min_pool_change_for_mip = 10000  # FIXED: Effectively disable mid-run MIP
        else:
            self.mip_time_limit = 3
            self.final_mip_time_limit = 15
            self.vnd_frequency = 200
            self.min_pool_change_for_mip = 10000  # FIXED: Effectively disable mid-run MIP
            
        self.mip_frequency = 150  # Baseline frequency for logging
        self.last_mip_improvement = 0
        self.mip_best_obj = float('inf')

    # NEW: Montoya-style initialization helpers
    def build_nn_tour(self, clients, arcs, depot="D0"):
        """Nearest-neighbor over customers only."""
        unvis = set(clients)
        tour = []
        cur = depot
        while unvis:
            nxt = min(unvis, key=lambda c: arcs[(cur, c)])
            tour.append(nxt)
            unvis.remove(nxt)
            cur = nxt
        return tour  # list of customers in order

    def split_tour_to_routes(self, tour, helper, checker, SI, depot_start="D0", depot_end="D0_end"):
        """
        DP split with caching optimization: vertices v0..vn over the tour; arc (i,j) is a candidate route
        D0 -> tour[i+1..j] -> D0_end.
        Cost = travel + charging time; if energy-infeasible, try FRVCP-like repair
        via StationInsertion/PL-charging (your MIPCheck).
        """
        n = len(tour)
        # dp[j] = best cost to cover first j customers; pred[j] = split point
        dp = [float("inf")] * (n + 1)
        pred = [-1] * (n + 1)
        dp[0] = 0.0
        
        # OPTIMIZED: Add caching for segment costs
        seg_cost = {}

        def route_cost(i, j):
            key = (i, j)
            if key in seg_cost:
                return seg_cost[key]
            
            route = [depot_start] + tour[i:j] + [depot_end]
            # Try to repair energy using your SI / PL charging
            if not helper.feasible_route(route):
                route = SI.supplement_station_insertion(route)
            c = self._paper_route_cost(route)  # uses shared checker + cache
            res = (c, route) if c < float("inf") else (float("inf"), None)
            seg_cost[key] = res
            return res

        best_route_for = {}
        for j in range(1, n + 1):
            for i in range(0, j):
                c, r = route_cost(i, j)
                if c < float("inf") and dp[i] + c < dp[j]:
                    dp[j] = dp[i] + c
                    pred[j] = i
                    best_route_for[(i, j)] = r

        # Reconstruct routes
        routes = []
        j = n
        if dp[j] == float("inf"):
            # fallback: seed one-by-one using SI
            for cust in tour:
                r = [depot_start, cust, depot_end]
                if not helper.feasible_route(r):
                    r = SI.supplement_station_insertion(r)
                routes.append(r)
            return routes

        while j > 0:
            i = pred[j]
            routes.append(best_route_for[(i, j)])
            j = i
        routes.reverse()
        return routes

    # NEW: Montoya VND integration
    def montoya_vnd(self, routes):
        """
        Montoya-style VND: per-route VND (relocate + 2-Opt) + Global Charging Improvement (GCI)
        """
        # 1) per-route VND (relocate + 2-Opt) in the paper's spirit
        improved = []
        for r in routes:
            r2 = self.vnd.relocate(r)
            r3 = self.vnd.two_opt(r2)
            improved.append(r3)

        # 2) Global Charging Improvement (GCI) over the whole solution
        improved2 = []
        for r in improved:
            r4 = self.charging_strategy.optimize_route_charging(r)  # GCI analogue
            improved2.append(r4)
        return improved2

    # NEW: Double-bridge perturbation + split operator
    def perturb_split(self, routes):
        """
        Double-bridge perturbation + split (ILS-like operator)
        1) Concatenate current routes into a customer sequence (TSP order)
        2) Double-bridge shake on sequence
        3) Split back to routes
        """
        # 1) Concatenate current routes into a customer sequence
        seq = []
        for r in routes:
            seq.extend([x for x in r if x not in ("D0","D0_end")])
        if len(seq) < 6:
            return routes
        
        # 2) Double-bridge shake on seq
        indices = sorted(sample(range(len(seq)), 4))
        i1, i2, i3, i4 = indices
        seq2 = seq[:i1] + seq[i3:i4] + seq[i2:i3] + seq[i1:i2] + seq[i4:]
        
        # 3) Split back to routes (as in initialization)
        return self.split_tour_to_routes(seq2, self.helper, self._cost_checker, self.si)

    def _paper_route_cost(self, route):
        """Cached (travel + charge) using MIPCheck breakdown - the exact paper objective."""
        key = tuple(route)
        if key not in self._cost_cache:
            bd = self._cost_checker.route_breakdown(route)
            # If infeasible, punish to avoid polluting pool
            self._cost_cache[key] = (bd["travel"] + bd["charge"]) if bd["feasible"] else float("inf")
        return self._cost_cache[key]

    def _paper_sol_cost(self, sol):
        """Total paper cost for solution."""
        return sum(self._paper_route_cost(r) for r in sol)

    def _add_solution_to_pool(self, routes):
        """OPTIMIZED: Store raw feasible routes; no local search here."""
        for route in routes:
            if len(route) > 2:
                # Just check feasibility and store - no VND or charging optimization here
                if self.helper.feasible_route(route):
                    cost = self._paper_route_cost(route)
                    customers = self.route_pool._get_customers(route, self.clients_set)
                    self.route_pool.add_route(route, cost, customers, True)

    def _apply_intensification_to_solution(self, solution):
        """OPTIMIZED: Apply VND and charging to top-2 most expensive routes only."""
        routes = [r for r in solution if len(r) > 2]
        if not routes:
            return solution
            
        # Sort by current paper cost and pick top-2 most expensive
        routes.sort(key=self._paper_route_cost, reverse=True)
        pick = set(map(tuple, routes[:2]))  # top-2 most expensive
        
        improved_solution = []
        for route in solution:
            if len(route) > 2 and tuple(route) in pick:
                # Apply VND first, then charging optimization
                vnd_route = self.vnd.vnd_single_route(route)
                optimized_route = self.charging_strategy.optimize_route_charging(vnd_route)
                improved_solution.append(optimized_route)
            else:
                improved_solution.append(route)
        return improved_solution

    def _ensure_pool_covers_all_customers(self):
        """Make sure the pool has at least one column for every customer (cheap fallback)."""
        route_ids, costs, cover = self.route_pool.get_route_data()
        covered = set()
        for r in route_ids:
            covered |= set(cover[r])

        missing = list(self.clients_set - covered)
        for c in missing:
            r = ["D0", c, "D0_end"]
            if not self.helper.energy(r):
                r = self.si.supplement_station_insertion(r)
            if self.helper.feasible_route(r):
                cost = self._paper_route_cost(r)
                customers = frozenset([c])
                self.route_pool.add_route(r, cost, customers, True)

    def _solve_route_pool_mip(self):
        """Single-phase MIP: minimize paper cost directly (no min-vehicles phase)."""
        route_ids, costs, cover = self.route_pool.get_route_data()
        if not route_ids:
            return None, float("inf")

        # Guarantee at least one column per customer
        self._ensure_pool_covers_all_customers()
        route_ids, costs, cover = self.route_pool.get_route_data()
        customers = list(self.clients_set)

        selected, v_used, total_cost = self.mip_solver.solve(
            route_ids, costs, cover, customers,
            max_vehicles=None,
            time_limit=self.mip_time_limit
        )
        if not selected:
            return None, float("inf")

        sol = []
        for route_id, is_sel in selected.items():
            if is_sel:
                r = self.route_pool.get_route_by_id(route_id)
                if r:
                    sol.append(r)
        
        # Update tracking
        self._pool_size_at_last_mip = self.route_pool.size()
        
        return sol, total_cost

    def _apply_rare_charging_optimization(self, candidate, best_cost):
        """Apply charging optimization only when candidate is about to become new global best."""
        candidate_cost = self._paper_sol_cost(candidate)
        
        # Only apply if candidate shows significant improvement (>0.1%)
        if candidate_cost < best_cost * 0.999:
            improved_candidate = []
            for route in candidate:
                optimized_route = self.charging_strategy.optimize_route_charging(route)
                improved_candidate.append(optimized_route)
            
            if self.helper.feasible_solution(improved_candidate):
                improved_cost = self._paper_sol_cost(improved_candidate)
                if improved_cost < candidate_cost:
                    return improved_candidate, improved_cost
        
        return candidate, candidate_cost

    def run(self, sigma1=25, sigma2=20, sigma3=21, rho=0.45, epsilon=None, mu=None, N=12000, 
            Nc=200, Ns=3500, NRR=400, NSR=10, nRR=80):
        """Enhanced ALNS with Montoya ILS+HC integration - optimized for speed."""
        
        # Enhanced parameter scaling
        n_customers = len(self.parameters["clients"])
        
        if epsilon is None:
            epsilon = (0.005) ** (1.0 / N)  # Slower cooling for more exploration
            
        if mu is None:
            mu = 0.15  # Higher initial temperature
        
        helper = self.helper
        
        # NEW: Build sequence-first/split-second initial solution (Montoya-like)
        tour = self.build_nn_tour(self.parameters["clients"], self.parameters["arcs"])
        initial_solution = self.split_tour_to_routes(tour, self.helper, self._cost_checker, self.si)
        
        # Apply initial VND+GCI
        initial_solution = self.montoya_vnd(initial_solution)
        
        self._add_solution_to_pool(initial_solution)
        
        # Use paper cost for temperature initialization
        initial_obj = self._paper_sol_cost(initial_solution)
        T = -(mu * initial_obj) / log(0.3)  # Start with 30% acceptance
        
        # Initialize operators - NEW: Add perturb_split to normal CR
        normal_cr_function_dict = self.normal_cr_function_dict()
        normal_cr_function_dict["ps"] = lambda routes: self.perturb_split(routes)  # Add perturb_split
        
        route_cr_function_dict = self.route_cr_function_dict()
        ci_function_dict = self.ci_function_dict()
        sr_function_dict = self.sr_function_dict()
        si_function_dict = self.si_function_dict()

        normal_cr_list = list(normal_cr_function_dict.keys())
        route_cr_list = list(route_cr_function_dict.keys())
        ci_list = list(ci_function_dict.keys())
        sr_list = list(sr_function_dict.keys())
        si_list = list(si_function_dict.keys())

        # Initialize weights - FIXED: Lower weight for perturb_split
        score_normal_cr = {key: [1, 0, 0] for key in normal_cr_list}
        score_normal_cr["ps"] = [1, 0, 0]  # FIXED: was 5, now 1
        
        score_route_cr = {key: [1, 0, 0] for key in route_cr_list}
        score_ci = {key: [1, 0, 0] for key in ci_list}
        score_sr = {key: [1, 0, 0] for key in sr_list}
        score_si = {key: [1, 0, 0] for key in si_list}

        # Track solutions
        best_solution = initial_solution
        prev_solution = initial_solution
        self.mip_best_obj = initial_obj
        
        start_time = time()
        
        print(f"Fast Montoya-enhanced ALNS: N={N}, customers={n_customers}")
        print(f"Pool limits: {self.route_pool.max_pool_size} total, {self.route_pool.max_per_signature} per signature")
        print(f"MIP: mostly end-game, {self.mip_time_limit}s limit")
        print(f"Initial solution (TSP+Split+VND): {initial_obj:.2f}, vehicles: {len(initial_solution)}")

        for i in range(1, N + 1):
            # OPTIMIZED: Apply VND + charging intensification less frequently
            if i % self.vnd_frequency == 0 and prev_solution:
                intensified_solution = self._apply_intensification_to_solution(prev_solution)
                
                if helper.feasible_solution(intensified_solution):
                    intensified_obj = self._paper_sol_cost(intensified_solution)
                    best_obj = self._paper_sol_cost(best_solution)
                    
                    if intensified_obj < best_obj:
                        best_solution = intensified_solution
                        prev_solution = intensified_solution
                        print(f"Iteration {i}: VND+Charging improvement {intensified_obj:.2f}")
                    
                    # Add intensified routes as extra columns to pool
                    self._add_solution_to_pool(intensified_solution)
            
            # Regular ALNS operations
            if i % NSR == 0:
                # Station removal/insertion
                sr_weights = [value[0] for key, value in score_sr.items()]
                sr_algo = choices(sr_list, weights=sr_weights, k=1)[0]
                si_weights = [value[0] for key, value in score_si.items()]
                si_algo = choices(si_list, weights=si_weights, k=1)[0]

                score_sr[sr_algo][2] += 1
                score_si[si_algo][2] += 1

                destroy = sr_function_dict[sr_algo](prev_solution)
                repair = [si_function_dict[si_algo](route) for route in destroy]

                if helper.feasible_solution(repair):
                    self._add_solution_to_pool(repair)
                    
                    repair_obj = self._paper_sol_cost(repair)
                    best_obj = self._paper_sol_cost(best_solution)
                    prev_obj = self._paper_sol_cost(prev_solution)
                    
                    # FIXED: Only run VND+GCI when candidate beats best
                    if repair_obj < best_obj:
                        repair = self.montoya_vnd(repair)
                        repair_obj = self._paper_sol_cost(repair)
                        repair, repair_obj = self._apply_rare_charging_optimization(repair, best_obj)
                        if repair_obj < best_obj:
                            prev_solution = repair
                            best_solution = repair
                            score_sr[sr_algo][1] += sigma1
                            score_si[si_algo][1] += sigma1
                    else:
                        # SA acceptance path without VND
                        delta = repair_obj - prev_obj
                        if (delta <= 0) or (random() < exp(-delta / T)):
                            prev_solution = repair
                            score_sr[sr_algo][1] += sigma2 if delta <= 0 else sigma3
                            score_si[si_algo][1] += sigma2 if delta <= 0 else sigma3

            elif i % NRR == 0:
                # Route removal/insertion
                for _ in range(nRR):
                    route_cr_weights = [value[0] for key, value in score_route_cr.items()]
                    route_cr_algo = choices(route_cr_list, weights=route_cr_weights, k=1)[0]
                    ci_weights = [value[0] for key, value in score_ci.items()]
                    ci_algo = choices(ci_list, weights=ci_weights, k=1)[0]

                    score_route_cr[route_cr_algo][2] += 1
                    score_ci[ci_algo][2] += 1

                    destroy = route_cr_function_dict[route_cr_algo](prev_solution)
                    repair = ci_function_dict[ci_algo](destroy, self.cr.removal)

                    if helper.feasible_solution(repair):
                        self._add_solution_to_pool(repair)
                        
                        repair_obj = self._paper_sol_cost(repair)
                        best_obj = self._paper_sol_cost(best_solution)
                        prev_obj = self._paper_sol_cost(prev_solution)
                        
                        # FIXED: Only run VND+GCI when candidate beats best
                        if repair_obj < best_obj:
                            repair = self.montoya_vnd(repair)
                            repair_obj = self._paper_sol_cost(repair)
                            repair, repair_obj = self._apply_rare_charging_optimization(repair, best_obj)
                            if repair_obj < best_obj:
                                prev_solution = repair
                                best_solution = repair
                                score_route_cr[route_cr_algo][1] += sigma1
                                score_ci[ci_algo][1] += sigma1
                        else:
                            # SA acceptance path without VND
                            delta = repair_obj - prev_obj
                            if (delta <= 0) or (random() < exp(-delta / T)):
                                prev_solution = repair
                                score_route_cr[route_cr_algo][1] += sigma2 if delta <= 0 else sigma3
                                score_ci[ci_algo][1] += sigma2 if delta <= 0 else sigma3

            else:
                # Customer removal/insertion
                normal_cr_weights = [value[0] for key, value in score_normal_cr.items()]
                normal_cr_algo = choices(normal_cr_list, weights=normal_cr_weights, k=1)[0]
                
                # FIXED: Throttle expensive perturb_split - only every 50 iterations
                if normal_cr_algo == "ps" and (i % 50 != 0):
                    # skip this operator this iteration; pick a normal one instead
                    normal_cr_algo = choices(
                        [k for k in normal_cr_list if k != "ps"],
                        weights=[score_normal_cr[k][0] for k in normal_cr_list if k != "ps"],
                        k=1
                    )[0]
                
                ci_weights = [value[0] for key, value in score_ci.items()]
                ci_algo = choices(ci_list, weights=ci_weights, k=1)[0]

                score_normal_cr[normal_cr_algo][2] += 1
                score_ci[ci_algo][2] += 1

                destroy = normal_cr_function_dict[normal_cr_algo](prev_solution)
                
                # NEW: Special acceptance rule for perturb_split (strict like ILS)
                if normal_cr_algo == "ps":
                    # For perturb_split, use strict acceptance (only if improves best)
                    repair = destroy  # perturb_split already returns complete solution
                    if helper.feasible_solution(repair):
                        repair_obj = self._paper_sol_cost(repair)
                        best_obj = self._paper_sol_cost(best_solution)
                        
                        # Apply Montoya VND only if it beats best
                        if repair_obj < best_obj:
                            repair = self.montoya_vnd(repair)
                            repair_obj = self._paper_sol_cost(repair)
                            if repair_obj < best_obj:
                                prev_solution = repair
                                best_solution = repair
                                score_normal_cr[normal_cr_algo][1] += sigma1
                                self._add_solution_to_pool(repair)
                else:
                    # Regular ALNS path
                    repair = ci_function_dict[ci_algo](destroy, self.cr.removal)

                    if helper.feasible_solution(repair):
                        self._add_solution_to_pool(repair)
                        
                        repair_obj = self._paper_sol_cost(repair)
                        best_obj = self._paper_sol_cost(best_solution)
                        prev_obj = self._paper_sol_cost(prev_solution)
                        
                        # FIXED: Only run VND+GCI when candidate beats best
                        if repair_obj < best_obj:
                            repair = self.montoya_vnd(repair)
                            repair_obj = self._paper_sol_cost(repair)
                            repair, repair_obj = self._apply_rare_charging_optimization(repair, best_obj)
                            if repair_obj < best_obj:
                                prev_solution = repair
                                best_solution = repair
                                score_normal_cr[normal_cr_algo][1] += sigma1
                                score_ci[ci_algo][1] += sigma1
                        else:
                            # SA acceptance path without VND
                            delta = repair_obj - prev_obj
                            if (delta <= 0) or (random() < exp(-delta / T)):
                                prev_solution = repair
                                score_normal_cr[normal_cr_algo][1] += sigma2 if delta <= 0 else sigma3
                                score_ci[ci_algo][1] += sigma2 if delta <= 0 else sigma3

            # FIXED: Rare MIP optimization - mostly end-game (or every 300 iterations)
            if (i % 300 == 0 or i == N) and self.route_pool.size() > 0:
                mip_solution, mip_obj = self._solve_route_pool_mip()
                if mip_solution and mip_obj < self.mip_best_obj:
                    improvement = self.mip_best_obj - mip_obj
                    print(f"Iter {i}: MIP improvement {self.mip_best_obj:.2f} -> {mip_obj:.2f} "
                          f"(ÃƒÆ’Ã…Â½ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â={improvement:.2f}, vehicles: {len(mip_solution)}, pool: {self.route_pool.size()})")
                    best_solution = mip_solution
                    prev_solution = mip_solution
                    self.mip_best_obj = mip_obj
                    self.last_mip_improvement = i

            # Weight updates
            if i % Nc == 0:
                for key, value in score_normal_cr.items():
                    if value[2] != 0:
                        score_normal_cr[key][0] = value[0] * (1 - rho) + rho * value[1] / value[2]
                for key in score_normal_cr:
                    score_normal_cr[key][1] = 0
                    score_normal_cr[key][2] = 0

                for key, value in score_ci.items():
                    if value[2] != 0:
                        score_ci[key][0] = value[0] * (1 - rho) + rho * value[1] / value[2]
                for key in score_ci:
                    score_ci[key][1] = 0
                    score_ci[key][2] = 0

                for key, value in score_route_cr.items():
                    if value[2] != 0:
                        score_route_cr[key][0] = value[0] * (1 - rho) + rho * value[1] / value[2]
                for key in score_route_cr:
                    score_route_cr[key][1] = 0
                    score_route_cr[key][2] = 0

            if i % Ns == 0:
                for key, value in score_sr.items():
                    if value[2] != 0:
                        score_sr[key][0] = value[0] * (1 - rho) + rho * value[1] / value[2]
                for key in score_sr:
                    score_sr[key][1] = 0
                    score_sr[key][2] = 0

                for key, value in score_si.items():
                    if value[2] != 0:
                        score_si[key][0] = value[0] * (1 - rho) + rho * value[1] / value[2]
                for key in score_si:
                    score_si[key][1] = 0
                    score_si[key][2] = 0

            # Temperature cooling
            T = T * epsilon

            # Clean up empty routes
            if ["D0", "D0_end"] in best_solution:
                best_solution.remove(["D0", "D0_end"])
            if ["D0", "D0_end"] in prev_solution:
                prev_solution.remove(["D0", "D0_end"])

        # Final optimizations
        print(f"Final optimizations with pool size: {self.route_pool.size()}")
        
        # Final intensification on best solution
        final_solution = self._apply_intensification_to_solution(best_solution)
        
        if helper.feasible_solution(final_solution):
            final_obj = self._paper_sol_cost(final_solution)
            if final_obj < self._paper_sol_cost(best_solution):
                print(f"Final intensification improvement: {self._paper_sol_cost(best_solution):.2f} -> {final_obj:.2f}")
                best_solution = final_solution
        
        # Final MIP with longer time limit (Montoya HC phase)
        old_time_limit = self.mip_time_limit
        self.mip_time_limit = self.final_mip_time_limit
        final_mip_solution, final_mip_obj = self._solve_route_pool_mip()
        self.mip_time_limit = old_time_limit  # Restore
        
        if final_mip_solution and final_mip_obj < self._paper_sol_cost(best_solution):
            improvement = self._paper_sol_cost(best_solution) - final_mip_obj
            print(f"Final MIP improvement: {self._paper_sol_cost(best_solution):.2f} -> {final_mip_obj:.2f} (ÃƒÆ’Ã…Â½ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â={improvement:.2f})")
            best_solution = final_mip_solution

        end_time = time()
        duration = end_time - start_time

        best_obj = self._paper_sol_cost(best_solution)
        
        print(f"Final statistics:")
        print(f"  Route pool final size: {self.route_pool.size()}")
        print(f"  Last MIP improvement at iteration: {self.last_mip_improvement}")
        print(f"  Total runtime: {duration:.2f}s")
        print(f"  Final objective (paper cost): {best_obj:.2f}")
        print(f"  Final vehicles: {len(best_solution)}")
        
        return best_obj, len(best_solution), initial_obj, len(initial_solution), duration, best_solution

    def normal_cr_function_dict(self):
        return {"r": self.cr.random_removal,
                "wd": self.cr.worst_distance_removal,
                "wt": self.cr.worst_time_removal,
                "s": self.cr.shaw_removal,
                "sp": self.cr.shaw_removal_prev,
                "sn": self.cr.shaw_removal_next,
                "z": self.cr.zone_removal,
                "zp": self.cr.zone_removal_prev,
                "zn": self.cr.zone_removal_next}

    def route_cr_function_dict(self):
        return {"RRR": self.cr.random_route_removal_RRR,
                "GRR": self.cr.greedy_route_removal_GRR}

    def ci_function_dict(self):
        return {"g": self.ci.greedy_customer_insertion,
                "r2": self.ci.regret_customer_insertion_2,
                "r3": self.ci.regret_customer_insertion_3,
                "t": self.ci.time_based_insertion,
                "z": self.ci.zone_insertion}

    def sr_function_dict(self):
        return {"r": self.sr.random_removal,
                "wd": self.sr.worst_distance_removal,
                "wc": self.sr.worst_charge_removal,
                "wcu": self.sr.worst_charge_usage_removal,
                "f": self.sr.full_removal}

    def si_function_dict(self):
        return {"gsi": self.si.greedy_station_insertion,
                "gsic": self.si.greedy_station_insertion_comparison,
                "bsi": self.si.best_station_insertion}