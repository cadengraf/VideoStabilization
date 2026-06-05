"""Project-local BLIP loading helpers."""

from transformers import BlipForConditionalGeneration, BlipForImageTextRetrieval, BlipProcessor


class BlipService:
    """Configurable BLIP loader for captioning and image-text matching."""

    _caption_processor_cache = {}
    _caption_model_cache = {}
    _itm_processor_cache = {}
    _itm_model_cache = {}

    def __init__(
        self,
        caption_model_name="Salesforce/blip-image-captioning-base",
        itm_model_name="Salesforce/blip-itm-base-coco",
        device="cpu",
        load_mode="lazy",
    ):
        self.caption_model_name = caption_model_name
        self.itm_model_name = itm_model_name
        self.device = device
        self.load_mode = str(load_mode).lower()
        self._caption_processor = None
        self._caption_model = None
        self._itm_processor = None
        self._itm_model = None
        self._caption_last_error = None
        self._itm_last_error = None
        if self.load_mode == "startup":
            self.load_caption()
            self.load_itm()

    def load_caption(self):
        """Load BLIP captioning lazily."""
        try:
            if self._caption_processor is None:
                self._caption_processor = self._caption_processor_cache.get(self.caption_model_name)
                if self._caption_processor is None:
                    self._caption_processor = BlipProcessor.from_pretrained(self.caption_model_name)
                    self._caption_processor_cache[self.caption_model_name] = self._caption_processor
            if self._caption_model is None:
                model_key = (self.caption_model_name, self.device)
                self._caption_model = self._caption_model_cache.get(model_key)
                if self._caption_model is None:
                    self._caption_model = BlipForConditionalGeneration.from_pretrained(self.caption_model_name)
                    self._caption_model.to(self.device)
                    self._caption_model.eval()
                    self._caption_model_cache[model_key] = self._caption_model
                else:
                    self._caption_model.to(self.device)
                    self._caption_model.eval()
            self._caption_last_error = None
            return True
        except Exception as exc:
            self._caption_last_error = f"{type(exc).__name__}: {exc}"
            self._caption_processor = None
            self._caption_model = None
            return False

    def load_itm(self):
        """Load BLIP image-text matching lazily."""
        try:
            if self._itm_processor is None:
                self._itm_processor = self._itm_processor_cache.get(self.itm_model_name)
                if self._itm_processor is None:
                    self._itm_processor = BlipProcessor.from_pretrained(self.itm_model_name)
                    self._itm_processor_cache[self.itm_model_name] = self._itm_processor
            if self._itm_model is None:
                model_key = (self.itm_model_name, self.device)
                self._itm_model = self._itm_model_cache.get(model_key)
                if self._itm_model is None:
                    self._itm_model = BlipForImageTextRetrieval.from_pretrained(self.itm_model_name)
                    self._itm_model.to(self.device)
                    self._itm_model.eval()
                    self._itm_model_cache[model_key] = self._itm_model
                else:
                    self._itm_model.to(self.device)
                    self._itm_model.eval()
            self._itm_last_error = None
            return True
        except Exception as exc:
            self._itm_last_error = f"{type(exc).__name__}: {exc}"
            self._itm_processor = None
            self._itm_model = None
            return False

    def caption(self, image, max_new_tokens=24):
        """Generate a caption for one PIL image."""
        if not self.load_caption():
            return None
        inputs = self._caption_processor(images=image, return_tensors="pt").to(self.device)
        output = self._caption_model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self._caption_processor.decode(output[0], skip_special_tokens=True)

    def image_text_match(self, image, text):
        """Return BLIP image-text matching probability for one image/prompt pair."""
        if not text or not self.load_itm():
            return -1.0
        inputs = self._itm_processor(images=image, text=text, return_tensors="pt").to(self.device)
        outputs = self._itm_model(**inputs, use_itm_head=True)
        logits = getattr(outputs, "itm_score", None)
        if logits is None:
            logits = getattr(outputs, "logits_per_image", None)
        if logits is None:
            return -1.0
        if logits.ndim == 2 and logits.shape[-1] >= 2:
            logits = logits[0]
            probs = logits.softmax(dim=-1)
            return float(probs[-1].detach().cpu())
        return float(logits.reshape(-1)[0].detach().cpu())

    def runtime_status(self):
        """Return one debug-friendly BLIP status snapshot."""
        return {
            "caption_model_name": self.caption_model_name,
            "caption_dependency_available": True,
            "caption_loaded": self._caption_model is not None and self._caption_processor is not None,
            "caption_last_error": self._caption_last_error,
            "itm_model_name": self.itm_model_name,
            "itm_dependency_available": True,
            "itm_loaded": self._itm_model is not None and self._itm_processor is not None,
            "itm_last_error": self._itm_last_error,
        }
