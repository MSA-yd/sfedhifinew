"""
Stage 4: Plug-and-Play in SFedHIFI
SFedHIFI-SNN Federated Unlearning Framework

Implements the reversible, client-local unlearning inference engine.
Key properties:
- Local闭环: Unlearning is done entirely at the client side, no global broadcast
- Physically isolated: Only the sparse patch A^f ⊙ S is modified; backbone M is frozen
- Knowledge reversible: Unloading the patch instantly restores original model state
- No global interference: Unlearning one client does not affect others
"""
import torch
import torch.nn as nn
import copy
import os


class UnlearningInferenceEngine:
    """Plug-and-play inference engine for federated unlearning.
    
    Manages the lifecycle of the sparse adapter patch at inference time:
    
    Modes:
        - 'unlearned': Apply patch (A^f ⊙ S active) — D_f suppressed
        - 'normal': Patch removed/bypassed — original model behavior
        - 'eval': Evaluate both modes
    
    The patch can be toggled at any time without affecting the backbone M.
    This enables:
    - Immediate deployment after unlearning
    - Instant rollback if client revokes the unlearning request
    - A/B testing of unlearning effectiveness
    
    Args:
        model: The backbone SNN model (e.g., CNN_FLANC)
        adapters: dict of {param_name: FLANCFILTERBankAdapter} from Stage 2
        saliency_masks: dict of {param_name: mask_tensor} from Stage 1
        device: torch device
    """
    
    def __init__(self, model, adapters=None, saliency_masks=None, device=None):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.adapters = adapters or {}
        self.saliency_masks = saliency_masks or {}
        self._is_unlearned = False
        self._patch_state_backup = {}
    
    def apply_patch(self):
        """Apply the unlearning patch — activate D_f suppression.
        
        After calling this, the model's forward pass includes the
        compensatory current A^f ⊙ S, suppressing D_f responses.
        
        This is the production mode for the unlearned client.
        """
        self._backup_patch_state()
        
        for name, adapter in self.adapters.items():
            if hasattr(adapter, 'apply_patch'):
                adapter.apply_patch()
        
        for name, mask in self.saliency_masks.items():
            if hasattr(self.model, name + '_adapter'):
                pass
        
        self._is_unlearned = True
        self.model.eval()
    
    def remove_patch(self):
        """Remove the unlearning patch — restore original model.
        
        After calling this, the model behaves exactly as it did before
        unlearning (both D_f and D_r knowledge are intact).
        """
        for name, adapter in self.adapters.items():
            if hasattr(adapter, 'remove_patch'):
                adapter.remove_patch()
        
        for name, mask in self.saliency_masks.items():
            if hasattr(self.model, name + '_saliency_mask'):
                fb = getattr(self.model, name)
                if fb.shape == mask.shape:
                    pass
        
        self._is_unlearned = False
        self.model.eval()
    
    def toggle_patch(self):
        """Toggle between unlearned and normal mode."""
        if self._is_unlearned:
            self.remove_patch()
        else:
            self.apply_patch()
        return self._is_unlearned
    
    def is_unlearned(self):
        """Return whether the unlearning patch is currently active."""
        return self._is_unlearned
    
    def _backup_patch_state(self):
        """Backup current filter_bank values before applying patch."""
        if not self._patch_state_backup:
            for name in self.adapters:
                if hasattr(self.model, name):
                    self._patch_state_backup[name] = (
                        getattr(self.model, name).data.clone()
                    )
    
    def restore_patch_state(self):
        """Restore filter banks from backup."""
        for name, data in self._patch_state_backup.items():
            if hasattr(self.model, name):
                getattr(self.model, name).data = data.clone()
    
    def export_patch(self, save_path):
        """Export only the sparse adapter patch for independent storage.
        
        This exports only A^f (the compensatory patch), not the backbone M.
        The backbone can be shared/reconstructed from the FL server.
        
        File format: {
            'adapters': {name: Af_tensor},
            'saliency_masks': {name: mask_tensor},
            'patch_state_backup': {name: original_tensor},
            'is_unlearned': bool,
        }
        
        Args:
            save_path: Path to save the patch state
        """
        patch_state = {
            'adapters': {},
            'saliency_masks': {},
            'patch_state_backup': {},
            'is_unlearned': self._is_unlearned,
        }
        
        for name, adapter in self.adapters.items():
            if hasattr(adapter, 'Af'):
                patch_state['adapters'][name] = adapter.Af.data.cpu()
            elif hasattr(adapter, 'get_adapter_state_dict'):
                patch_state['adapters'][name] = adapter.get_adapter_state_dict()
        
        for name, mask in self.saliency_masks.items():
            patch_state['saliency_masks'][name] = mask.cpu()
        
        for name, data in self._patch_state_backup.items():
            patch_state['patch_state_backup'][name] = data.cpu()
        
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        torch.save(patch_state, save_path)
        return save_path
    
    def import_patch(self, load_path):
        """Import a pre-trained sparse adapter patch.
        
        Loads A^f and S from disk and applies them to the model.
        The backbone M is not overwritten.
        
        Args:
            load_path: Path to the saved patch state
        """
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Patch file not found: {load_path}")
        
        patch_state = torch.load(load_path, map_location=self.device)
        
        self._is_unlearned = patch_state.get('is_unlearned', False)
        
        if 'saliency_masks' in patch_state:
            self.saliency_masks = {
                k: v.to(self.device) for k, v in patch_state['saliency_masks'].items()
            }
        
        if 'patch_state_backup' in patch_state:
            self._patch_state_backup = {
                k: v.to(self.device) for k, v in patch_state['patch_state_backup'].items()
            }
        
        if 'adapters' in patch_state:
            for name, adapter_data in patch_state['adapters'].items():
                if name in self.adapters:
                    if hasattr(self.adapters[name], 'load_adapter_state_dict'):
                        self.adapters[name].load_adapter_state_dict(adapter_data)
                    elif hasattr(self.adapters[name], 'Af'):
                        if isinstance(adapter_data, dict):
                            self.adapters[name].Af.data = (
                                adapter_data['Af'].to(self.device)
                            )
                        else:
                            self.adapters[name].Af.data = adapter_data.to(self.device)
        
        if self._is_unlearned:
            self.apply_patch()
    
    def inference(self, x, mode='unlearned'):
        """Run inference with the specified unlearning mode.
        
        Args:
            x: Input tensor [N, C, H, W]
            mode: 'unlearned' (patch applied) or 'normal' (patch removed)
        
        Returns:
            model output tensor
        """
        from spikingjelly.activation_based import functional
        
        if mode == 'unlearned' and not self._is_unlearned:
            self.apply_patch()
        elif mode == 'normal' and self._is_unlearned:
            self.remove_patch()
        
        self.model.eval()
        with torch.no_grad():
            functional.set_step_mode(self.model, 'm')
            outputs = self.model(x)
            functional.reset_net(self.model)
        
        return outputs


class FLUnlearningCoordinator:
    """Coordinates unlearning within the FL workflow.
    
    This class bridges the unlearning module with the existing FL training
    loop, enabling unlearning to be triggered at appropriate points in
    the federated learning process.
    
    Key responsibilities:
    - Trigger unlearning for specific clients at appropriate FL rounds
    - Manage the communication between FL server and unlearning module
    - Ensure unlearning does not interfere with global model aggregation
    - Support selective unlearning (one client, multiple clients, rounds)
    
    Args:
        fl_trainer: The FL Trainer instance from trainer_FL.py
        args: Experiment arguments including unlearning config
    """
    
    def __init__(self, fl_trainer, args):
        self.fl_trainer = fl_trainer
        self.args = args
        self.unlearning_agents = {}  # client_id -> UnlearningInferenceEngine
        self.unlearning_history = {}
    
    def trigger_unlearning(self, forget_client_id, forget_loader, retain_loader):
        """Trigger the full 4-stage unlearning pipeline for a client.
        
        This is the main entry point for initiating unlearning within
        the FL workflow. It should be called after an FL round when
        the client requests data removal.
        
        Args:
            forget_client_id: ID of the client to unlearn
            forget_loader: DataLoader with the client's forget data D_f
            retain_loader: DataLoader with the client's retain data D_r
        
        Returns:
            UnlearningInferenceEngine: The configured inference engine
        """
        from .agent_unlearning import SFedHIFIUnlearningAgent
        
        agent = self.fl_trainer.agent_list[forget_client_id]
        
        ul_agent = SFedHIFIUnlearningAgent(agent, self.args)
        ul_agent.full_unlearn(
            forget_client_id,
            forget_loader,
            retain_loader
        )
        
        engine = UnlearningInferenceEngine(
            model=ul_agent.base_agent.model_list[0],
            adapters=ul_agent.adapters,
            saliency_masks=ul_agent.saliency_masks,
            device=ul_agent.device
        )
        
        self.unlearning_agents[forget_client_id] = engine
        
        self.unlearning_history[forget_client_id] = {
            'forget_client_id': forget_client_id,
            'triggered_at_round': self.fl_trainer.epoch,
        }
        
        return engine
    
    def is_client_unlearned(self, client_id):
        """Check if a client has been unlearned."""
        return client_id in self.unlearning_agents
    
    def get_inference_engine(self, client_id):
        """Get the inference engine for a specific client."""
        return self.unlearning_agents.get(client_id)
    
    def remove_unlearning(self, client_id):
        """Remove unlearning for a client (restore original model).
        
        Useful when a client revokes their unlearning request or when
        the unlearning was applied in error.
        """
        if client_id in self.unlearning_agents:
            engine = self.unlearning_agents[client_id]
            engine.remove_patch()
            del self.unlearning_agents[client_id]
            
            if client_id in self.unlearning_history:
                self.unlearning_history[client_id]['revoked_at_round'] = (
                    self.fl_trainer.epoch
                )
    
    def get_unlearning_summary(self):
        """Get a summary of all unlearning operations performed."""
        summary = {
            'n_unlearned_clients': len(self.unlearning_agents),
            'total_rounds': self.fl_trainer.epoch,
            'clients': [],
        }
        
        for client_id, engine in self.unlearning_agents.items():
            history = self.unlearning_history.get(client_id, {})
            summary['clients'].append({
                'client_id': client_id,
                'triggered_at_round': history.get('triggered_at_round', 'N/A'),
                'revoked': client_id not in self.unlearning_agents,
            })
        
        return summary
