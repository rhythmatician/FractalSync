//! Deterministic allocation of the offline quadtree refinement budget.
//!
//! Exact midpoint subdivision gives every depth-d tile the same fraction 4^-d
//! of the root's chart area. Ordering unresolved tiles by increasing depth is
//! therefore exactly largest-chart-area-first, without a floating-point area
//! comparison. Node identity breaks equal-area ties deterministically.
//!
//! This ordering chooses where to spend construction work. It does not change
//! certificate acceptance, enlarge covered domains, or fill unresolved tiles.
//! A future non-quadtree subdivision must use a different area priority.

use serde::{Deserialize, Serialize};
use std::{cmp::Reverse, collections::BinaryHeap};

/// Construction policy, retained in the artifact for reproducible comparisons.
/// Missing fields in version-one artifacts retain their original depth-first
/// policy; the builder can separately choose a new default for fresh work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefinementOrder {
    #[default]
    DepthFirst,
    LargestAreaFirst,
}

enum Worklist {
    DepthFirst(Vec<usize>),
    LargestAreaFirst(BinaryHeap<Reverse<(usize, usize)>>),
}

pub(crate) struct RefinementQueue {
    worklist: Worklist,
}

impl RefinementQueue {
    pub(crate) fn new(order: RefinementOrder) -> Self {
        Self {
            worklist: match order {
                RefinementOrder::DepthFirst => Worklist::DepthFirst(Vec::new()),
                RefinementOrder::LargestAreaFirst => Worklist::LargestAreaFirst(BinaryHeap::new()),
            },
        }
    }

    /// The root has depth zero. The caller owns node creation and leaf budgets.
    pub(crate) fn push_root(&mut self, id: usize) {
        match &mut self.worklist {
            Worklist::DepthFirst(stack) => stack.push(id),
            Worklist::LargestAreaFirst(heap) => heap.push(Reverse((0, id))),
        }
    }

    /// `depth` is the children's depth, and `children` is the canonical quadrant
    /// order. Reversing only the DFS insertion reproduces recursive work order.
    pub(crate) fn push_children(&mut self, children: [usize; 4], depth: usize) {
        match &mut self.worklist {
            Worklist::DepthFirst(stack) => stack.extend(children.into_iter().rev()),
            Worklist::LargestAreaFirst(heap) => {
                heap.extend(children.into_iter().map(|id| Reverse((depth, id))));
            }
        }
    }

    pub(crate) fn pop(&mut self) -> Option<usize> {
        match &mut self.worklist {
            Worklist::DepthFirst(stack) => stack.pop(),
            Worklist::LargestAreaFirst(heap) => heap.pop().map(|Reverse((_, id))| id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_area_finishes_pending_parent_depth_before_descendants() {
        let mut queue = RefinementQueue::new(RefinementOrder::LargestAreaFirst);
        queue.push_root(0);
        assert_eq!(queue.pop(), Some(0));
        queue.push_children([1, 2, 3, 4], 1);
        assert_eq!(queue.pop(), Some(1));
        queue.push_children([5, 6, 7, 8], 2);
        assert_eq!(queue.pop(), Some(2));
        assert_eq!(queue.pop(), Some(3));
        assert_eq!(queue.pop(), Some(4));
        assert_eq!(queue.pop(), Some(5));
    }

    #[test]
    fn depth_first_retains_recursive_quadrant_work_order() {
        let mut queue = RefinementQueue::new(RefinementOrder::DepthFirst);
        queue.push_root(0);
        assert_eq!(queue.pop(), Some(0));
        queue.push_children([1, 2, 3, 4], 1);
        assert_eq!(queue.pop(), Some(1));
        queue.push_children([5, 6, 7, 8], 2);
        for id in [5, 6, 7, 8, 2, 3, 4] {
            assert_eq!(queue.pop(), Some(id));
        }
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn equal_area_ties_are_independent_of_insertion_order() {
        fn order(groups: [[usize; 4]; 2]) -> Vec<usize> {
            let mut queue = RefinementQueue::new(RefinementOrder::LargestAreaFirst);
            for group in groups {
                queue.push_children(group, 3);
            }
            std::iter::from_fn(|| queue.pop()).collect()
        }
        let first = [8, 9, 10, 11];
        let second = [4, 5, 6, 7];
        assert_eq!(order([first, second]), order([second, first]));
        assert_eq!(order([first, second]), (4..12).collect::<Vec<_>>());
    }

    #[test]
    fn sixteen_leaf_budget_is_distributed_across_all_root_quadrants() {
        // Deliberately unresolved test oracle: no tile is accepted before its
        // descendants are considered. This isolates the finite-budget failure
        // that allowed recursive DFS to spend all five splits in one corner.
        fn leaf_depths(policy: RefinementOrder) -> Vec<usize> {
            let mut queue = RefinementQueue::new(policy);
            let mut depths = vec![0];
            let mut leaves = 1;
            let mut final_depths = Vec::new();
            queue.push_root(0);
            while let Some(id) = queue.pop() {
                if leaves + 3 <= 16 {
                    leaves += 3;
                    let child_depth = depths[id] + 1;
                    let children = std::array::from_fn(|_| {
                        let child = depths.len();
                        depths.push(child_depth);
                        child
                    });
                    queue.push_children(children, child_depth);
                } else {
                    final_depths.push(depths[id]);
                }
            }
            assert_eq!(leaves, 16);
            assert_eq!(final_depths.len(), 16);
            final_depths
        }
        let fair = leaf_depths(RefinementOrder::LargestAreaFirst);
        assert!(fair.iter().all(|depth| *depth == 2));
        let recursive = leaf_depths(RefinementOrder::DepthFirst);
        assert_eq!(recursive.iter().copied().max(), Some(5));
        assert!(recursive.contains(&1));
    }
}
