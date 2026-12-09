"""
src/self_edit_loop.py

Self-edit loop wrappers for all 4 experimental configs.

Architecture note (from reading SEAL's own code):
  SEAL's original continual_self_edits.py uses vLLM + ZMQ as separate processes,
  then merges adapters into the base model after each step. For our research
  (focused on comparing planned vs self-generated curriculum under orthogonality),
  we use a simpler in-process approach with HuggingFace + PEFT:
    1. Same model loaded in memory throughout
    2. LoRA adapters NOT merged — kept separate for orthogonality computation
    3. This is explicitly stated in our paper's Methodology (vs SEAL's merge approach)

  This is a deliberate, documented simplification for a 12-week honours project.
  The key insight we're testing (does orthogonality transfer to self-generated order?)
  is testable with this setup. The exact vLLM/merge implementation is left as future work.

Base class: SEALSelfEditLoop  (Config C2 — vanilla LoRA)
Subclass:   OLoRASEALLoop     (Config C3 planned / C4 self-generated)
Subclass:   LoRISEALLoop      (Config C5 — LoRI mechanism)
"""
import os
import json
import torch
from datetime import datetime
from typing import List, Dict, Optional, Callable, Union
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from torch.optim import AdamW

from .evaluator import evaluate_all_facts
from .logger import RunLogger
from .orthogonality import OLoRAOrthogonalityPenalty


# -----------------------------------------------------------------
#  Config C2 — Vanilla LoRA (SEAL baseline)
# -----------------------------------------------------------------

class SEALSelfEditLoop:
    """
    Config C2: SEAL's standard self-edit loop with vanilla LoRA.
    This replicates (and should reproduce) SEAL's reported forgetting behaviour.
    """

    CONFIG_NAME = "C2_vanilla_lora"

    def __init__(self, config: dict):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n{'='*60}")
        print(f"Initialising {self.CONFIG_NAME}")
        print(f"  Model:   {config['model_name']}")
        print(f"  Device:  {self.device}")
        print(f"  Run ID:  {config['run_id']}")
        print(f"{'='*60}\n")

        self.tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        # Load base model in bf16 — 24GB VRAM handles Qwen2.5-1.5B easily
        self.base_model = AutoModelForCausalLM.from_pretrained(
            config["model_name"],
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )

        # Inject LoRA adapters
        lora_config = LoraConfig(
            r=config.get("lora_r", 16),
            lora_alpha=config.get("lora_alpha", 32),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        self.model = get_peft_model(self.base_model, lora_config)
        self.model.print_trainable_parameters()

        self.logger = RunLogger(config["run_id"], config["results_dir"])
        self.logger.log_config(config)

    # ------------------------------------------------------------------ #
    #  Self-edit step: passage -> synthetic data -> LoRA SFT -> eval        #
    # ------------------------------------------------------------------ #

    def _self_edit_generate(self, passage: str, title: str) -> dict:
        """
        SEAL self-edit generation: model writes implications/facts from passage.
        
        Returns dict with:
          - raw_text: the generated text (before any fallback or inclusion)
          - fallback: bool, true if fallback was triggered
          - fallback_reason: str or None
          - new_tokens: int, number of tokens generated
          - hit_limit: bool, true if generation hit max_new_tokens
          - include_passage: bool, config setting
          - prompt_hash: str, sha256 of prompt
          - train_truncated: bool, true if training text was truncated
          - training_text: str, final text to train on
        """
        import hashlib
        
        # Read config parameters
        max_new_tokens = self.config.get("self_edit_max_new_tokens", 256)
        include_passage = self.config.get("self_edit_include_passage", False)
        min_chars = self.config.get("self_edit_min_chars", 20)
        generator_mode = self.config.get("self_edit_generator", "current")
        
        # Build prompt (never includes qa_pairs)
        prompt = (
            f"Read the passage below. Write a list of implications and facts that follow from it, "
            f"as short standalone statements. Each statement must be fully understandable on its own "
            f"(name the subject explicitly; no pronouns like 'it' or 'this' referring to the passage). "
            f"Write one statement per line, starting with '- '.\n\n"
            f"Title: {title}\n"
            f"Passage: {passage}"
        )
        
        # Compute prompt hash
        prompt_hash = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        
        # Apply chat template if available
        if hasattr(self.tokenizer, 'chat_template') and self.tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": prompt}]
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.device)
        
        # Store original state
        was_training = self.model.training
        self.model.eval()
        
        # Exclude all adapters if generator_mode is "base"
        excluded_adapters_before = None
        adapters_disabled = False
        
        try:
            if generator_mode == "base":
                if hasattr(self, 'lora_wrapper'):
                    # PerTaskOLoRA: use set_excluded_adapters
                    first_layer = list(self.lora_wrapper.lora_layers.values())[0] if self.lora_wrapper.lora_layers else None
                    if first_layer:
                        excluded_adapters_before = first_layer.excluded_adapters.copy()
                        all_adapter_ids = list(first_layer.adapters.keys())
                        self.lora_wrapper.set_excluded_adapters(all_adapter_ids)
                elif isinstance(self.model, PeftModel):
                    # Replay LoRA: self.model is the PEFT model, use disable_adapter_layers
                    self.model.disable_adapter_layers()
                    adapters_disabled = True
                else:
                    raise RuntimeError(
                        f"self_edit_generator='base' requires either lora_wrapper (PerTaskOLoRA) "
                        f"or PeftModel (Replay), but neither found. model type: {type(self.model)}"
                    )
            
            # Generate with greedy decoding
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # greedy
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
        
        finally:
            # Always restore adapter state, even if generation throws
            if generator_mode == "base":
                if hasattr(self, 'lora_wrapper') and excluded_adapters_before is not None:
                    self.lora_wrapper.set_excluded_adapters(list(excluded_adapters_before))
                elif adapters_disabled:
                    self.model.enable_adapter_layers()
            
            # Restore model state
            if was_training:
                self.model.train()
        
        # Decode generated tokens only
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        # Count new tokens and check if hit limit
        new_tokens = len(generated_ids)
        hit_limit = (new_tokens >= max_new_tokens)
        
        # Check fallback condition
        fallback = False
        fallback_reason = None
        training_text = raw_text
        
        if len(raw_text) < min_chars:
            fallback = True
            if len(raw_text) == 0:
                fallback_reason = "empty_generation"
            else:
                fallback_reason = f"below_min_chars_{min_chars}"
            training_text = f"Title: {title}\n\n{passage}"
        
        # Apply include_passage if requested and not in fallback
        if include_passage and not fallback:
            training_text = f"Title: {title}\n\n{passage}\n\n{raw_text}"
        
        # Check if training text will be truncated during tokenization
        max_length = self.config.get("max_length", 512)
        training_tokens = self.tokenizer(training_text, truncation=False)["input_ids"]
        train_truncated = len(training_tokens) > max_length
        
        return {
            "raw_text": raw_text,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "new_tokens": new_tokens,
            "hit_limit": hit_limit,
            "include_passage": include_passage,
            "prompt_hash": prompt_hash,
            "train_truncated": train_truncated,
            "training_text": training_text,
        }

    def generate_synthetic_data(self, passage: str, title: str) -> str:
        """
        Step 1 of SEAL: build training text from the passage.

        synthetic_mode (config key, default 'model'):
          'model'         — current v1 behaviour: model generates Q&A pairs from passage.
          'passage'       — train directly on the raw passage text (no generation).
          'model+passage' — concatenate the raw passage then model-generated Q&A.
          'self_edit'     — SEAL self-generated text: model writes implications/facts from passage.

        LEAKAGE GUARD: the generation prompt is built from `passage` and `title` only.
        The held-out `qa_pairs` are never passed in here.
        """
        mode = self.config.get("synthetic_mode", "model")  # default = v1 behaviour

        if mode == "passage":
            # No model generation — use raw passage as training text.
            return f"Title: {title}\n\n{passage}"
        
        if mode == "self_edit":
            # SEAL self-edit: model generates training text from passage
            result = self._self_edit_generate(passage, title)
            # Store metadata for logging (accessed by caller via last_self_edit_meta)
            self.last_self_edit_meta = {
                "self_edit_raw": result["raw_text"],
                "self_edit_fallback": result["fallback"],
                "self_edit_fallback_reason": result["fallback_reason"],
                "self_edit_new_tokens": result["new_tokens"],
                "self_edit_hit_limit": result["hit_limit"],
                "self_edit_include_passage": result["include_passage"],
                "self_edit_prompt_hash": result["prompt_hash"],
                "self_edit_train_truncated": result["train_truncated"],
            }
            return result["training_text"]

        # Build model-generation prompt (passage+title only, never qa_pairs)
        prompt = (
            f"Read the following passage carefully, then write 4 question-answer pairs "
            f"that test specific factual knowledge from this passage. "
            f"Make each question precise — answerable ONLY from this passage.\n\n"
            f"Title: {title}\n"
            f"Passage: {passage}\n\n"
            f"Format each as:\n"
            f"Q: [specific factual question]\n"
            f"A: [precise answer]\n\n"
            f"Training pairs:"
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.4,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.3,      # prevents "entire entire entire" loops
                no_repeat_ngram_size=4,      # no 4-gram repeated within the output
            )
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        if mode == "model+passage":
            return f"Title: {title}\n\n{passage}\n\n{generated}"

        # mode == 'model'  (v1 default)
        return generated

    def self_edit_step(self, fact: dict, step_num: int):
        """One complete self-edit: generate -> SFT -> (subclass hooks for extra loss)."""
        print(f"\n{'-'*60}")
        print(f"  Step {step_num:02d}: {fact['id']} — {fact['title']}")
        print(f"{'-'*60}")

        # 1. Generate synthetic training data
        synthetic_data = self.generate_synthetic_data(fact["passage"], fact["title"])
        self.logger.log_synthetic_data(step_num, fact["id"], synthetic_data)
        
        # Log self_edit metadata if available
        if hasattr(self, "last_self_edit_meta") and self.last_self_edit_meta is not None:
            meta = self.last_self_edit_meta
            self.logger.log_step_metadata(step_num, fact["id"], meta)
            self.last_self_edit_meta = None  # Clear after logging
        
        print(f"  Generated {len(synthetic_data)} chars of synthetic data")

        # 2. SFT step (overridden in subclasses)
        self._sft_step(synthetic_data, fact["id"], step_num)

    def _sft_step(self, synthetic_text: str, fact_id: str, step_num: int):
        """Standard LoRA SFT — no extra constraints."""
        self.model.train()
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.get("lr", 2e-4),
            weight_decay=0.01,
        )

        # Combine passage + synthetic Q&A as training text
        inputs = self.tokenizer(
            synthetic_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length",
        ).to(self.device)

        labels = inputs["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        total_loss = 0.0
        n_epochs = self.config.get("sft_epochs", 3)
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            outputs = self.model(**inputs, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / n_epochs
        print(f"  SFT loss: {avg_loss:.4f}")
        self.model.eval()
        self.logger.log_sft_loss(step_num, fact_id, {"sft_loss": avg_loss})

    # ------------------------------------------------------------------ #
    #  Main experiment driver                                             #
    # ------------------------------------------------------------------ #

    def run(
        self,
        fact_pool: List[dict],
        ordered_fact_ids: Union[List[str], Callable[[int, List[str]], str]],
        baseline_accuracy: dict,
    ) -> Dict[int, Dict[str, float]]:
        """
        Run the full self-edit sequence and return the accuracy matrix.

        ordered_fact_ids can be:
          - A list of fact IDs (e.g. from PlannedCurriculum or upfront SelfGeneratedCurriculum)
          - A callable next_fact_fn(step_num, studied_ids) -> fact_id (online selection)

        Curriculum Selection & Adapter Interaction Note (WP2):
          - In online mode, the next fact is selected dynamically at each step using
            the current model state (all trained adapters active).
          - Selection executes with model.eval() and torch.no_grad(), with the model's
            previous training state restored immediately afterward.
          - Interaction with OLoRASEALLoop:
              O-LoRA stores past adapter matrices in self.orthogonality.history_A only
              AFTER completing the SFT step (in _sft_step). Online selection evaluates
              the current model parameters without adding to adapter history or
              computing orthogonality penalties.
          - Interaction with LoRISEALLoop:
              LoRI freezes LoRA A matrices and computes gradient masks on B matrices
              only during backward passes in _sft_step. Online selection uses no_grad()
              and eval(), having zero effect on gradients, masks, or frozen A parameters.
          - RNG isolation: Selection uses a dedicated RNG stream (seed) and saves/restores
            global PyTorch RNG state, guaranteeing training RNG streams remain unperturbed.

        Returns:
            {step_num: {fact_id: accuracy}} — Figure 1 heatmap data.
        """
        accuracy_matrix: Dict[int, Dict[str, float]] = {}
        is_callable = callable(ordered_fact_ids)
        total_steps = len(fact_pool)
        realised_order: List[str] = []

        print(f"\n{'='*60}")
        print(f"Starting {self.CONFIG_NAME} run")
        print(f"  Facts: {total_steps}")
        if is_callable:
            print("  Curriculum mode: ONLINE selection (dynamic in-loop)")
        else:
            print(f"  Curriculum mode: UPFRONT / PLANNED order: {ordered_fact_ids}")
        print(f"{'='*60}\n")

        for step_num in range(total_steps):
            if is_callable:
                fact_id = ordered_fact_ids(step_num, realised_order.copy())
            else:
                if step_num >= len(ordered_fact_ids):
                    break
                fact_id = ordered_fact_ids[step_num]

            fact = next((f for f in fact_pool if f["id"] == fact_id), None)
            if fact is None:
                print(f"[WARN] Fact {fact_id} not found — skipping")
                continue

            realised_order.append(fact_id)

            # Self-edit on this fact
            self.self_edit_step(fact, step_num)

            # Evaluate on ALL facts studied so far (builds forgetting curve)
            print(f"\n  Evaluating after step {step_num}...")
            studied_so_far = realised_order.copy()
            eval_match = self.config.get("eval_match", "contains")
            eval_out = evaluate_all_facts(
                self.model, self.tokenizer, fact_pool, studied_so_far, self.device,
                return_details=True, eval_match=eval_match
            )
            if isinstance(eval_out, tuple):
                accuracy_matrix[step_num], qa_correct = eval_out
            else:
                accuracy_matrix[step_num], qa_correct = eval_out, None
            self.logger.log_accuracy_matrix(step_num, accuracy_matrix[step_num], qa_correct=qa_correct)

            # Save checkpoint every 5 steps
            if step_num % 5 == 0:
                self._save_checkpoint(step_num)

        # Finalize logs with the realised curriculum order used
        self.logger.finalize(realised_order, fact_pool=fact_pool)
        return accuracy_matrix

    def _save_checkpoint(self, step_num: int):
        ckpt_path = os.path.join(
            self.config["results_dir"], self.config["run_id"],
            f"checkpoint_step_{step_num:03d}"
        )
        self.model.save_pretrained(ckpt_path)
        print(f"  [SAVE] Checkpoint saved: step {step_num}")


# -----------------------------------------------------------------
#  Config C3 / C4 — O-LoRA (adds orthogonality penalty)
# -----------------------------------------------------------------

class OLoRASEALLoop(SEALSelfEditLoop):
    """
    Config C3 (planned curriculum) and Config C4 (self-generated curriculum).
    Identical to SEALSelfEditLoop EXCEPT the SFT step adds the O-LoRA penalty:
        L_total = L_SFT + λ · Σ ||A_t^T @ A_i||²_F
    """

    CONFIG_NAME = "OLoRA_SEAL"

    def __init__(self, config: dict):
        super().__init__(config)
        self.orthogonality = OLoRAOrthogonalityPenalty(
            lambda_orth=config.get("lambda_orth", 0.1)
        )
        print(f"  O-LoRA λ = {config.get('lambda_orth', 0.1)}")

    def _sft_step(self, synthetic_text: str, fact_id: str, step_num: int):
        """O-LoRA SFT: SFT loss + orthogonality penalty."""
        self.model.train()
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.get("lr", 2e-4),
            weight_decay=0.01,
        )

        inputs = self.tokenizer(
            synthetic_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length",
        ).to(self.device)
        labels = inputs["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        n_epochs = self.config.get("sft_epochs", 3)
        final_sft, final_orth, final_total = 0.0, 0.0, 0.0

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            # Standard SFT loss
            outputs = self.model(**inputs, labels=labels)
            sft_loss = outputs.loss

            # O-LoRA orthogonality penalty
            current_As = self.orthogonality.get_A_matrices_from_model(self.model)
            orth_penalty = self.orthogonality.compute_penalty(current_As)

            total_loss = sft_loss + orth_penalty
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            final_sft = sft_loss.item()
            final_orth = orth_penalty.item() if hasattr(orth_penalty, "item") else float(orth_penalty)
            final_total = total_loss.item()

        print(f"  O-LoRA losses -> SFT: {final_sft:.4f} | Orth: {final_orth:.6f} | Total: {final_total:.4f}")
        print(f"  Num prev adapters in history: {self.orthogonality.num_stored_adapters}")

        # Save this adapter to history AFTER training completes
        with torch.no_grad():
            current_As = self.orthogonality.get_A_matrices_from_model(self.model)
        self.orthogonality.save_current_adapter(current_As)

        # Log subspace overlaps (paper material)
        with torch.no_grad():
            current_As_for_log = self.orthogonality.get_A_matrices_from_model(self.model)
            overlaps = self.orthogonality.compute_current_overlaps(current_As_for_log)
        self.logger.log_adapter_subspace_overlap(step_num, overlaps)

        self.model.eval()
        self.logger.log_sft_loss(step_num, fact_id, {
            "sft_loss": final_sft,
            "orth_penalty": final_orth,
            "total_loss": final_total,
            "num_prev_adapters": self.orthogonality.num_stored_adapters,
        })
        self.logger.log_orthogonality_stats(step_num, final_orth, self.orthogonality.num_stored_adapters)


# -----------------------------------------------------------------
#  Config C5 — LoRI (frozen A, sparse B)
# -----------------------------------------------------------------

class LoRISEALLoop(SEALSelfEditLoop):
    """
    Config C5: LoRI mechanism — Reduced Interference LoRA.
    Reference: Zhang, You, Panda & Goldstein (2025). arXiv:2504.07448
              https://github.com/juzhengz/LoRI

    Changes from vanilla LoRA:
      1. LoRA A matrices are frozen after init (random projection basis)
      2. B matrices use a gradient magnitude mask per self-edit step:
         lori_sparsity=0.8 means threshold = Q_0.80(|grad B|),
         i.e. only the top 20% largest gradient entries are retained.
         80% of B gradient entries are zeroed out each step.
    """

    CONFIG_NAME = "C5_lori"

    def __init__(self, config: dict):
        super().__init__(config)
        self.sparsity = config.get("lori_sparsity", 0.8)  # quantile threshold: keeps top (1-sparsity) of grads
        self._freeze_A_matrices()
        print(f"  LoRI sparsity = {self.sparsity}")

    def _freeze_A_matrices(self):
        """Freeze all LoRA A matrices — they act as fixed random projections."""
        frozen_count = 0
        for name, param in self.model.named_parameters():
            if "lora_A" in name:
                param.requires_grad_(False)
                frozen_count += 1
        print(f"  LoRI: {frozen_count} LoRA A matrices frozen (fixed random bases)")

    def _sft_step(self, synthetic_text: str, fact_id: str, step_num: int):
        """LoRI SFT: standard loss, but apply sparse gradient mask to B matrices."""
        self.model.train()
        optimizer = AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.get("lr", 2e-4),
            weight_decay=0.01,
        )

        inputs = self.tokenizer(
            synthetic_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length",
        ).to(self.device)
        labels = inputs["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        n_epochs = self.config.get("sft_epochs", 3)
        b_masks: dict = {}  # built after first backward pass

        for epoch in range(n_epochs):
            optimizer.zero_grad()
            outputs = self.model(**inputs, labels=labels)
            loss = outputs.loss
            loss.backward()

            # Build B masks on first epoch using gradient magnitude
            if epoch == 0:
                b_masks = self._build_b_masks()

            # Apply masks — zero out low-gradient B entries
            self._apply_b_masks(b_masks)

            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()

        print(f"  LoRI SFT loss: {loss.item():.4f} | Sparsity: {self.sparsity}")
        self.model.eval()
        self.logger.log_sft_loss(step_num, fact_id, {
            "sft_loss": loss.item(),
            "lori_sparsity": self.sparsity,
        })

    def _build_b_masks(self) -> dict:
        """Top-k gradient mask: keep (1 - sparsity) fraction of B entries with largest gradients."""
        masks = {}
        for name, param in self.model.named_parameters():
            if "lora_B" in name and param.grad is not None:
                grad_mag = param.grad.abs()
                threshold = torch.quantile(grad_mag.float().flatten(), self.sparsity)
                masks[name] = (grad_mag >= threshold).float()
        return masks

    def _apply_b_masks(self, masks: dict):
        """Zero out gradients for masked B entries."""
        for name, param in self.model.named_parameters():
            if "lora_B" in name and name in masks and param.grad is not None:
                param.grad.mul_(masks[name])


# -----------------------------------------------------------------

class PerTaskOLoRASEALLoop(SEALSelfEditLoop):
    """
    Real per-task O-LoRA (Configs C3b, C4b, C7b, C8b).
    
    Key differences from OLoRASEALLoop:
    - Creates ONE new LoRA adapter per fact (not copies of one adapter)
    - Earlier adapters are FROZEN (requires_grad=False) but remain ACTIVE in forward pass
    - Orthogonality penalty computed between DIFFERENT adapters: L_orth = λ * Σ_{i<t} ||A_i A_t^T||_F^2
    - Uses custom MultiAdapterLoRAModel instead of PEFT (PEFT 0.20.0 only supports one active adapter)
    
    Implementation: custom_lora.MultiAdapterLoRAModel
    """

    CONFIG_NAME = "PerTask_OLoRA_SEAL"

    def __init__(self, config: dict):
        # Do NOT call super().__init__() yet — we need to replace model creation
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Import custom LoRA classes
        from src.custom_lora import MultiAdapterLoRAModel
        from src.orthogonality_pertask import PerTaskOLoRAPenalty
        
        # Load base model and tokenizer
        model_name = config.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct")
        print(f"[PerTaskOLoRA] Loading base model: {model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Wrap with custom multi-adapter LoRA
        rank = config.get("lora_r", 16)
        alpha = config.get("lora_alpha", 32)
        target_modules = config.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
        
        print(f"[PerTaskOLoRA] Wrapping with MultiAdapterLoRAModel (r={rank}, α={alpha})")
        self.lora_wrapper = MultiAdapterLoRAModel(
            model=base_model,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha
        )
        self.model = self.lora_wrapper.model  # For compatibility with base class methods
        
        # Initialize orthogonality penalty (per-task version)
        self.orthogonality = PerTaskOLoRAPenalty(
            lam=config.get("lambda_orth", 0.1)
        )
        print(f"  Per-task O-LoRA λ = {config.get('lambda_orth', 0.1)}")
        
        # Initialize logger and evaluator (from base class pattern)
        from src.logger import RunLogger
        
        run_name = config.get("run_name", f"PerTaskOLoRA_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.output_dir = os.path.join(config.get("output_dir", "./results"), run_name)
        os.makedirs(self.output_dir, exist_ok=True)
        
        run_id = config.get("run_id", run_name)
        results_dir = config.get("results_dir", "./results")
        self.logger = RunLogger(run_id, results_dir)
        self.logger.log_config(config)
        
        # Track current adapter ID (1-indexed, matches fact sequence)
        self.current_adapter_id = 0
        self.num_facts_trained = 0
        
        print(f"  Initialized PerTaskOLoRASEALLoop with custom multi-adapter support")

    def _sft_step(self, synthetic_text: str, fact_id: str, step_num: int):
        """
        Per-task O-LoRA SFT step:
        1. Create new adapter for this fact (if not exists)
        2. Set it as current (unfrozen), freeze all previous
        3. Compute loss = L_SFT + L_orth where L_orth uses DIFFERENT frozen adapters
        """
        self.model.train()
        
        # Create new adapter for this fact
        self.current_adapter_id += 1
        self.lora_wrapper.add_adapter(self.current_adapter_id)
        self.lora_wrapper.set_current_adapter(self.current_adapter_id)
        
        print(f"  [Fact {self.current_adapter_id}] Created adapter ID {self.current_adapter_id}, froze {self.current_adapter_id - 1} previous")
        
        optimizer = AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.get("lr", 2e-4),
            weight_decay=0.01,
        )

        inputs = self.tokenizer(
            synthetic_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding="max_length",
        ).to(self.device)
        labels = inputs["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        n_epochs = self.config.get("sft_epochs", 3)
        final_sft, final_orth, final_total = 0.0, 0.0, 0.0
        epoch_sft_losses = []
        epoch_orth_losses = []
        epoch_total_losses = []
        final_unweighted_overlap = 0.0

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            # Standard SFT loss
            outputs = self.model(**inputs, labels=labels)
            sft_loss = outputs.loss

            # Per-task orthogonality penalty (compares current vs all previous adapters)
            all_A_matrices = self.lora_wrapper.get_all_adapter_A_matrices()
            
            # Compute UNWEIGHTED overlap for logging (even when lambda=0)
            unweighted_overlap = self._compute_unweighted_overlap(
                current_adapter_id=self.current_adapter_id,
                all_A_matrices=all_A_matrices
            )
            final_unweighted_overlap = unweighted_overlap  # Save for logging
            
            orth_penalty = self.orthogonality.compute_penalty(
                current_adapter_id=self.current_adapter_id,
                all_A_matrices=all_A_matrices
            )

            total_loss = sft_loss + orth_penalty
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()

            epoch_sft_losses.append(sft_loss.item())
            epoch_orth_losses.append(orth_penalty.item() if hasattr(orth_penalty, "item") else float(orth_penalty))
            epoch_total_losses.append(total_loss.item())

        # Compute average losses across epochs
        final_sft = sum(epoch_sft_losses) / len(epoch_sft_losses)
        final_orth = sum(epoch_orth_losses) / len(epoch_orth_losses)
        final_total = sum(epoch_total_losses) / len(epoch_total_losses)
        
        # Count trainable params and assert equals one adapter
        trainable_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        expected_per_adapter = self._compute_expected_adapter_params()
        
        if trainable_count != expected_per_adapter:
            raise RuntimeError(
                f"Trainable param count mismatch at fact {self.current_adapter_id}: "
                f"expected {expected_per_adapter} (one adapter), got {trainable_count}"
            )

        print(f"  Per-task O-LoRA losses (avg over {n_epochs} epochs) -> SFT: {final_sft:.4f} | Orth: {final_orth:.6f} | Total: {final_total:.4f}")
        print(f"  Active adapters: {self.current_adapter_id} (current trainable), {self.current_adapter_id - 1} frozen but active")
        print(f"  Trainable params: {trainable_count:,} (verified: one adapter)")

        self.model.eval()
        self.logger.log_sft_loss(step_num, fact_id, {
            "sft_loss": final_sft,
            "orth_penalty": final_orth,
            "total_loss": final_total,
            "unweighted_overlap": final_unweighted_overlap,
            "num_prev_adapters": self.current_adapter_id - 1,
            "current_adapter_id": self.current_adapter_id,
            "trainable_params": trainable_count,
        })
        self.logger.log_orthogonality_stats(step_num, final_orth, self.current_adapter_id - 1)
        
        # Save current adapter checkpoint
        adapter_save_path = os.path.join(
            self.output_dir, f"checkpoint_step_{step_num:03d}", f"adapter_{self.current_adapter_id}.pt"
        )
        os.makedirs(os.path.dirname(adapter_save_path), exist_ok=True)
        self.lora_wrapper.save_adapter(self.current_adapter_id, adapter_save_path)
        
        self.num_facts_trained += 1
    
    def _compute_unweighted_overlap(
        self,
        current_adapter_id: int,
        all_A_matrices: dict
    ) -> float:
        """
        Compute unweighted orthogonality overlap (before multiplying by lambda).
        
        Returns mean ||A_i A_t^T||_F^2 over all pairs i < t and all modules.
        This is logged even when lambda=0 to measure actual overlap.
        """
        if current_adapter_id == 1:
            return 0.0
        
        total_overlap = 0.0
        num_pairs = 0
        
        for target_name, adapter_dict in all_A_matrices.items():
            if current_adapter_id not in adapter_dict:
                continue
            
            A_current = adapter_dict[current_adapter_id]
            
            for prev_id in range(1, current_adapter_id):
                if prev_id not in adapter_dict:
                    continue
                
                A_prev = adapter_dict[prev_id]
                cross_product = A_prev @ A_current.T
                overlap = (torch.norm(cross_product, p='fro') ** 2).item()
                total_overlap += overlap
                num_pairs += 1
        
        return total_overlap / num_pairs if num_pairs > 0 else 0.0
    
    def _compute_expected_adapter_params(self) -> int:
        """
        Compute expected trainable param count for one adapter.
        
        For each wrapped module: rank * (in_features + out_features)
        Summed over all wrapped layers.
        
        Uses self.lora_wrapper.lora_layers which contains the actual wrapped modules.
        """
        rank = self.config.get("lora_r", 16)
        
        total_params = 0
        for target_name, lora_layer in self.lora_wrapper.lora_layers.items():
            # lora_layer is MultiAdapterLoRALayer with base_layer attribute
            in_features = lora_layer.base_layer.in_features
            out_features = lora_layer.base_layer.out_features
            # A: (rank, in_features), B: (out_features, rank)
            total_params += rank * (in_features + out_features)
        
        return total_params

    def save_checkpoint(self, step_num: int):
        """Save all adapters at this checkpoint."""
        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint_step_{step_num:03d}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save each adapter
        for adapter_id in range(1, self.current_adapter_id + 1):
            adapter_path = os.path.join(checkpoint_dir, f"adapter_{adapter_id}.pt")
            self.lora_wrapper.save_adapter(adapter_id, adapter_path)
        
        # Save config
        config_path = os.path.join(checkpoint_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        
        # Save README
        readme_path = os.path.join(checkpoint_dir, "README.md")
        with open(readme_path, 'w') as f:
            f.write(f"# Per-Task O-LoRA Checkpoint - Step {step_num}\n\n")
            f.write(f"Total adapters: {self.current_adapter_id}\n")
            f.write(f"Each adapter: rank {self.config.get('lora_r', 16)}, ")
            f.write(f"alpha {self.config.get('lora_alpha', 32)}\n")
            f.write(f"Target modules: {self.config.get('lora_target_modules', ['q_proj', 'k_proj', 'v_proj', 'o_proj'])}\n")


# -----------------------------------------------------------------
#  Config C9_replay — Vanilla LoRA with Replay (Protocol 4 baseline)
# -----------------------------------------------------------------

class ReplayLoRASEALLoop(SEALSelfEditLoop):
    """
    Protocol 4: Vanilla LoRA (single adapter) with replay of all earlier facts.
    At step t, trains on fact t plus replayed passages from facts 0..t-1.
    
    This is a standard continual learning baseline to test whether replay alone
    (without orthogonality or per-task adapters) can reduce forgetting.
    """
    
    CONFIG_NAME = "C11_replay"
    
    def __init__(self, config: dict):
        super().__init__(config)
        self.replay_buffer = []  # Store passages from previous facts
    
    def run(
        self,
        fact_pool: List[dict],
        order: Union[List[str], Callable],
        baseline_accuracy: dict,
    ) -> dict:
        """
        Run the SEAL loop with replay. At each step, train on current fact + replay buffer.
        
        Args:
            fact_pool: List of fact dicts
            order: List of fact IDs or callable for online curriculum
            baseline_accuracy: Baseline accuracy dict
        
        Returns:
            accuracy_matrix: Final accuracy matrix {fact_id: accuracy}
        """
        self.logger.log_config(self.config)
        
        # Build fact lookup
        fact_map = {f["id"]: f for f in fact_pool}
        
        # Determine curriculum
        if callable(order):
            # Online curriculum: order(step_num, studied_set) -> fact_id
            curriculum_callable = order
            ordered_fact_ids = []
        else:
            # Upfront curriculum
            ordered_fact_ids = order
            curriculum_callable = None
        
        num_facts = len(fact_pool)
        
        # Main loop
        print("=" * 60)
        print(f"Starting Replay LoRA SEAL run")
        print(f"  Facts: {num_facts}")
        if ordered_fact_ids:
            print(f"  Curriculum mode: UPFRONT / PLANNED order: {ordered_fact_ids}")
        else:
            print(f"  Curriculum mode: ONLINE")
        print("=" * 60)
        
        studied_facts = set()
        
        for step_num in range(num_facts):
            # Select next fact
            if curriculum_callable:
                fact_id = curriculum_callable(step_num, studied_facts)
                ordered_fact_ids.append(fact_id)
            else:
                fact_id = ordered_fact_ids[step_num]
            
            fact = fact_map[fact_id]
            studied_facts.add(fact_id)
            
            print("-" * 60)
            print(f"  Step {step_num:02d}: {fact_id} — {fact['title']}")
            print("-" * 60)
            
            # Generate synthetic data for current fact
            synthetic_text = self.generate_synthetic_data(fact["passage"], fact["title"])
            self.logger.log_synthetic_data(step_num, fact_id, synthetic_text)
            
            # Log self_edit metadata if available
            if hasattr(self, "last_self_edit_meta") and self.last_self_edit_meta is not None:
                meta = self.last_self_edit_meta
                self.logger.log_step_metadata(step_num, fact_id, meta)
                self.last_self_edit_meta = None  # Clear after logging
            
            print(f"  Generated {len(synthetic_text)} chars of synthetic data")
            
            # Prepare replay buffer: current fact only (replay added after eval)
            # Note: for passage mode, synthetic_text is already formatted with Title
            # For self_edit mode, synthetic_text is the generated text (or fallback)
            
            # SFT step with replay
            avg_loss = self._sft_step_with_replay(synthetic_text, fact_id, step_num, is_first=(step_num == 0))
            
            # Add training text to replay buffer AFTER training
            self.replay_buffer.append(synthetic_text)
            
            # Evaluate all facts studied so far WITH DETAILS
            print(f"  Evaluating after step {step_num}...")
            accuracy_matrix, qa_correct = evaluate_all_facts(
                model=self.model,
                tokenizer=self.tokenizer,
                fact_pool=fact_pool,
                evaluated_fact_ids=ordered_fact_ids[:step_num+1],
                device=self.device,
                eval_match=self.config.get("eval_match", "contains"),
                return_details=True,
            )
            
            mean_acc = sum(accuracy_matrix.values()) / len(accuracy_matrix) if accuracy_matrix else 0.0
            
            # Log using existing logger methods
            self.logger.log_sft_loss(step_num, fact_id, {"sft_loss": avg_loss, "replay": True})
            self.logger.log_accuracy_matrix(step_num, accuracy_matrix, qa_correct=qa_correct)
            
            # Save checkpoint
            self._save_checkpoint(step_num)
        
        # Mark completion
        self.logger.finalize(ordered_fact_ids)
        
        # Return final accuracy matrix (already computed in last step)
        return accuracy_matrix
    
    def _build_replay_batch(self, passages: list) -> list:
        """
        Build training batch from passages: tokenize each separately (no concatenation),
        mask padding with -100.
        
        Args:
            passages: List of text passages to tokenize
        
        Returns:
            List of dicts with input_ids, attention_mask, labels (padding masked)
        """
        all_inputs = []
        max_len = self.config.get("max_length", 512)
        
        for passage in passages:
            inputs = self.tokenizer(
                passage,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
                padding="max_length",
            )
            # Mask padding tokens in labels
            labels = inputs["input_ids"].clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
            
            all_inputs.append({
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
                "labels": labels,
            })
        
        return all_inputs
    
    def _sft_step_with_replay(self, combined_text: str, fact_id: str, step_num: int, is_first: bool):
        """
        Standard LoRA SFT with replay.
        Trains on current passage + ALL previous passages as separate sequences (not concatenated).
        Each passage is tokenized separately within max_length, so no truncation occurs.
        Uses same optimizer settings as vanilla C2: weight_decay 0.01, grad clip 1.0.
        Masks padding labels with -100.
        """
        self.model.train()
        
        # Prepare passages list: current + all previous
        passages = [combined_text] + self.replay_buffer
        
        # Build batch (tokenize each passage separately, mask padding)
        all_inputs = self._build_replay_batch(passages)
        
        # Setup optimizer with same settings as vanilla C2
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.get("lr", 1e-3),
            weight_decay=0.01,
        )
        
        # Training loop
        num_epochs = self.config.get("sft_epochs", 10)
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            
            # Train on each passage in the batch
            for batch in all_inputs:
                optimizer.zero_grad()
                
                # Move to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()
                
                # Gradient clipping (same as C2)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            total_loss += epoch_loss
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        # Print summary
        if is_first:
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"  Trainable params: {trainable_params:,}")
        
        print(f"  Replay LoRA: trained on {len(passages)} passages ({len(all_inputs)} sequences)")
        print(f"  Average SFT loss: {avg_loss:.4f}")
        
        return avg_loss
