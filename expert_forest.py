import json
import os

import torch
import torch.nn.functional as F


def _prototype_center(prototype, device):
    prototype = prototype.to(device)
    if prototype.dim() == 1:
        return F.normalize(prototype, p=2, dim=0)
    return F.normalize(prototype.mean(dim=0), p=2, dim=0)


def _pair_key(a, b):
    a, b = int(a), int(b)
    return f"{min(a, b)}-{max(a, b)}"


class LLMGuidedExpertForest:
    """
    Hierarchical expert forest for rehearsal-free CIL.

    The forest stores no raw samples and no instance-level feature replay buffer.
    It keeps only compact descriptors: class prototypes, expert centers, class
    assignments and adapter indices. New experts are created from an offline
    LLM prior and can inherit an adapter from their closest parent expert.
    """

    def __init__(self, prior_path, device="cpu", top_k=2, route_scale=1.0):
        with open(prior_path, "r", encoding="utf-8") as f:
            self.prior = json.load(f)
        self.device = device
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.class_names = {int(k): v for k, v in self.prior["classes"].items()}
        self.prior_experts = {
            int(e["id"]): {
                "name": e["name"],
                "classes": [int(c) for c in e["classes"]],
            }
            for e in self.prior["experts"]
        }
        self.prior_class_to_group = {}
        for group_id, group in self.prior_experts.items():
            for class_id in group["classes"]:
                self.prior_class_to_group[class_id] = group_id

        self.experts = {}
        self.class_to_expert = {}
        self.expert_centers = {}
        self.class_prototypes = {}
        self.group_roots = {}
        self.next_expert_id = 0

    @classmethod
    def from_dataset(cls, dataset_name, base_dir, device="cpu", top_k=2, route_scale=1.0):
        prior_path = os.path.join(base_dir, "llm_priors", f"{dataset_name}.json")
        if not os.path.exists(prior_path):
            raise FileNotFoundError(f"LLM prior file not found: {prior_path}")
        return cls(prior_path, device=device, top_k=top_k, route_scale=route_scale)

    def prior_similarity(self, class_a, class_b):
        pair = self.prior.get("pairwise", {}).get(_pair_key(class_a, class_b))
        if not pair:
            return 0.0
        return float(pair.get("total", 0.0))

    def _new_expert(self, group_id, classes, adapter_index, parent_id=None, source="root"):
        expert_id = self.next_expert_id
        self.next_expert_id += 1
        group = self.prior_experts.get(group_id, {"name": f"group_{group_id}"})
        self.experts[expert_id] = {
            "id": expert_id,
            "group_id": group_id,
            "name": group["name"],
            "classes": list(classes),
            "adapter_index": int(adapter_index),
            "parent_id": parent_id,
            "source": source,
        }
        for class_id in classes:
            self.class_to_expert[int(class_id)] = expert_id
        return expert_id

    def register_task(self, new_classes, model, is_base=False, clone_from_adapter=None):
        """
        Create experts for incoming classes and bind them to model adapters.

        Base classes create root experts per LLM prior group. Incremental
        classes create child experts if their prior group already has a root,
        inheriting the root adapter without modifying the parent.
        """
        grouped = {}
        for class_id in new_classes:
            group_id = self.prior_class_to_group.get(int(class_id), -1)
            grouped.setdefault(group_id, []).append(int(class_id))

        registrations = []
        for group_id, classes in sorted(grouped.items()):
            parent_id = self.group_roots.get(group_id)
            if is_base or parent_id is None:
                adapter_index = model.add_adapter(clone_from=clone_from_adapter)
                expert_id = self._new_expert(
                    group_id=group_id,
                    classes=classes,
                    adapter_index=adapter_index,
                    parent_id=None,
                    source="base_root" if is_base else "incremental_root",
                )
                self.group_roots[group_id] = expert_id
            else:
                parent_adapter = self.experts[parent_id]["adapter_index"]
                adapter_index = model.add_adapter(clone_from=parent_adapter)
                expert_id = self._new_expert(
                    group_id=group_id,
                    classes=classes,
                    adapter_index=adapter_index,
                    parent_id=parent_id,
                    source="inherited_child",
                )
            registrations.append((expert_id, classes))
        return registrations

    def adapter_for_class(self, class_id):
        expert_id = self.class_to_expert[int(class_id)]
        return self.experts[expert_id]["adapter_index"]

    def path_for_expert(self, expert_id):
        path = []
        current_id = int(expert_id)
        while current_id is not None:
            path.append(current_id)
            current_id = self.experts[current_id]["parent_id"]
        path.reverse()
        return path

    def path_for_class(self, class_id):
        expert_id = self.class_to_expert[int(class_id)]
        return self.path_for_expert(expert_id)

    def path_adapter_weights_for_class(self, fused_features, class_id):
        """
        Return adapter ids and per-sample path weights for one class.

        This is the path-fusion part inspired by adaptive expert forests: a
        class is predicted by integrating all experts on its root-to-leaf path
        instead of using only the isolated leaf expert.
        """
        path = self.path_for_class(class_id)
        adapter_indices = [self.experts[expert_id]["adapter_index"] for expert_id in path]
        if len(path) == 1:
            weights = torch.ones(fused_features.shape[0], 1, device=fused_features.device)
            return adapter_indices, weights

        scores = []
        normalized_features = F.normalize(fused_features, p=2, dim=1)
        leaf_expert = path[-1]
        class_prototype = self.class_prototypes.get(int(class_id))
        if class_prototype is not None:
            class_prototype = class_prototype.to(fused_features.device)
            class_score = torch.matmul(normalized_features, class_prototype)
        else:
            class_score = torch.zeros(fused_features.shape[0], device=fused_features.device)
        for expert_id in path:
            center = self.expert_centers.get(expert_id)
            if center is None:
                score = torch.zeros(fused_features.shape[0], device=fused_features.device)
            else:
                center = center.to(fused_features.device)
                score = torch.matmul(normalized_features, center)
            if expert_id == leaf_expert:
                score = 0.5 * (score + class_score)
            scores.append(score.unsqueeze(1))
        score_tensor = torch.cat(scores, dim=1)
        if score_tensor.shape[1] == 1:
            weights = torch.ones_like(score_tensor)
        else:
            score_mean = score_tensor.mean(dim=1, keepdim=True)
            score_std = score_tensor.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
            normalized_scores = (score_tensor - score_mean) / score_std
            weights = F.softmax(normalized_scores, dim=1)
        return adapter_indices, weights

    def adapter_for_classes(self, class_ids):
        expert_ids = {self.class_to_expert[int(c)] for c in class_ids}
        if len(expert_ids) != 1:
            raise ValueError(f"Classes {class_ids} belong to multiple experts: {expert_ids}")
        expert_id = next(iter(expert_ids))
        return self.experts[expert_id]["adapter_index"], expert_id

    def freeze_all_adapters_except(self, model, adapter_index):
        for i, adapter in enumerate(model.adapters):
            adapter.requires_grad_(i == int(adapter_index))

    def contrast_classes_for(self, expert_classes, available_classes, min_classes=2):
        """
        Return the compact supervised class set for one expert.

        A single-class expert has no useful cross-entropy gradient by itself, so
        we add the closest available negative class according to the offline LLM
        prior. Multi-class experts stay specialized on their owned classes.
        """
        contrast = list(dict.fromkeys(int(c) for c in expert_classes))
        if len(contrast) >= min_classes:
            return contrast

        candidates = [int(c) for c in available_classes if int(c) not in contrast]
        candidates = sorted(
            candidates,
            key=lambda c: max(self.prior_similarity(c, owned) for owned in contrast),
            reverse=True,
        )
        for class_id in candidates:
            contrast.append(class_id)
            if len(contrast) >= min_classes:
                break
        return contrast

    def update_centers(self, prototype_bank):
        self.expert_centers = {}
        self.class_prototypes = {
            int(class_id): _prototype_center(prototype, self.device)
            for class_id, prototype in prototype_bank.items()
        }
        for expert_id, expert in self.experts.items():
            prototypes = [
                _prototype_center(prototype_bank[c], self.device)
                for c in expert["classes"]
                if c in prototype_bank
            ]
            if prototypes:
                center = torch.stack(prototypes, dim=0).mean(dim=0)
                self.expert_centers[expert_id] = F.normalize(center, p=2, dim=0)
        return self

    def route_scores(self, fused_features, current_seen_indices):
        if not self.expert_centers:
            return None, None
        active_experts = sorted({
            self.class_to_expert[c]
            for c in current_seen_indices
            if c in self.class_to_expert and self.class_to_expert[c] in self.expert_centers
        })
        if not active_experts:
            return None, None
        centers = torch.stack([self.expert_centers[e] for e in active_experts], dim=0).to(fused_features.device)
        scores = torch.matmul(F.normalize(fused_features, p=2, dim=1), centers.T)
        return scores, active_experts

    def route_weights_over_adapters(self, fused_features, current_seen_indices, adapter_count):
        scores, active_experts = self.route_scores(fused_features, current_seen_indices)
        weights = torch.zeros(fused_features.shape[0], adapter_count, device=fused_features.device)
        if scores is None:
            if adapter_count > 0:
                weights[:, :adapter_count] = 1.0 / adapter_count
            return weights

        k = min(self.top_k, scores.shape[1])
        top_scores, top_cols = torch.topk(scores, k=k, dim=1)
        soft = F.softmax(top_scores, dim=1)
        for rank in range(k):
            expert_ids = [active_experts[col.item()] for col in top_cols[:, rank]]
            for row, expert_id in enumerate(expert_ids):
                adapter_idx = self.experts[expert_id]["adapter_index"]
                weights[row, adapter_idx] += soft[row, rank]
        return weights

    def class_bias(self, fused_features, current_seen_indices):
        scores, active_experts = self.route_scores(fused_features, current_seen_indices)
        if scores is None:
            return None
        k = min(self.top_k, scores.shape[1])
        _, top_indices = torch.topk(scores, k=k, dim=1)
        class_bias = torch.zeros(
            (fused_features.shape[0], len(current_seen_indices)),
            device=fused_features.device,
        )
        for local_expert_col, expert_id in enumerate(active_experts):
            class_cols = [
                idx for idx, class_id in enumerate(current_seen_indices)
                if self.class_to_expert.get(class_id) == expert_id
            ]
            if not class_cols:
                continue
            selected = (top_indices == local_expert_col).any(dim=1)
            if selected.any():
                rows = selected.nonzero(as_tuple=True)[0]
                cols = torch.tensor(class_cols, device=fused_features.device, dtype=torch.long)
                class_bias[rows.unsqueeze(1), cols.unsqueeze(0)] = (
                    scores[rows, local_expert_col].unsqueeze(1) * self.route_scale
                )
        return class_bias

    def summary(self):
        lines = ["LLM-guided hierarchical expert forest summary:"]
        for expert_id in sorted(self.experts):
            expert = self.experts[expert_id]
            names = [self.class_names.get(c, str(c)) for c in expert["classes"]]
            has_center = expert_id in self.expert_centers
            lines.append(
                f"  expert={expert_id} adapter={expert['adapter_index']} parent={expert['parent_id']} "
                f"group={expert['name']} classes={expert['classes']} labels={names} "
                f"source={expert['source']} center_ready={has_center}"
            )
        if len(self.experts) == 0:
            lines.append("  <empty>")
        return "\n".join(lines)
