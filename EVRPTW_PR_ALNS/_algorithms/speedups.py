class RouteEvaluator:
    """
    Fast per-route evaluator with memoization.
    Returns (cost, breakdown). cost = travel + charge, or +inf if infeasible.
    """
    def __init__(self, checker):
        self.checker = checker
        self.cache = {}          # key: tuple(route) -> (cost, bd)
        self.hits = 0            # optional: debugging
        self.misses = 0

    def cost_of(self, route):
        """Get (cost, breakdown) for a route with caching."""
        key = tuple(route)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        bd = self.checker.route_breakdown(route)
        if not bd["feasible"]:
            val = (float("inf"), bd)
        else:
            val = (bd["travel"] + bd["charge"], bd)
        self.cache[key] = val
        return val

    def delta_total(self, routes, ridx, new_route, current_total):
        """
        Calculate new total cost if we replace routes[ridx] with new_route.
        Returns: (new_total_cost, new_route_cost, old_route_cost)
        """
        old_cost, _ = self.cost_of(routes[ridx])
        new_cost, _ = self.cost_of(new_route)
        return current_total - old_cost + new_cost, new_cost, old_cost

    def clear_cache(self):
        """Clear the cache."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    def cache_stats(self):
        """Return cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        return {
            'size': len(self.cache),
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate
        }