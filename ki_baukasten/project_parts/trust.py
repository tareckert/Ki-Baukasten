"""
ki_baukasten.project_parts.trust
================================

**Vertrauen** – Test, Basis, Kalibrierung, Unsicherheit, Erklärungen, Fairness, Robustheit, Diagnose.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, TrustMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ..core import ConfigError
from ..training.data_utils import to_device
from ..training.paradigms import call_model

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class TrustMixin:
    """Vertrauen: Test, Basis, Kalibrierung, Unsicherheit, Erklärungen, Fairness, Robustheit, Diagnose (wird in ``Project`` eingemischt)."""

    # ================================================================ Vertrauen
    def _eval_data(self, data: Any = None, prefer_test: bool = False) -> Any:
        if data is not None:
            return data
        candidates = [self.test_data] if prefer_test else []
        candidates.append(getattr(self.trainer, "val_data", None))
        for c in candidates:
            if c is not None:
                return c
        try:
            val = self.data().val if self.config.data.name != "none" else None
        except (OSError, ValueError):                 # z. B. nach load() ohne die Original-Daten
            val = None
        if val is not None:
            return val
        if self.test_data is not None:                # z. B. nach föderiertem Training: keine eigene Validierung
            return self.test_data
        raise ConfigError("Keine Validierungsdaten – erst trainieren (train) oder Daten übergeben.")

    @torch.no_grad()
    def _outputs(self, data: Any, limit: int = 20000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(Ausgaben, Ziele, Eingaben) über einen Datensatz im Eval-Modus."""
        from ..training.data_utils import make_loader
        from ..training.paradigms import main_output

        model = self._ensure_model()
        was = model.training
        model.eval()
        device = self._device()
        outs, targets, inputs, n = [], [], [], 0
        try:
            for batch in make_loader(data, self.config.training.eval_batch_size or self.config.training.batch_size,
                                     False):
                batch = to_device(batch, device)
                if "targets" not in batch:
                    raise ConfigError("Die Daten haben keine Ziele ('targets').")
                out = main_output(call_model(model, batch["inputs"], attention_mask=batch.get("attention_mask"),
                                             lengths=batch.get("lengths")))
                outs.append(out.float().cpu())
                targets.append(batch["targets"].cpu())
                inputs.append(batch["inputs"].cpu() if isinstance(batch["inputs"], torch.Tensor) else None)
                n += out.shape[0]
                if n >= limit:
                    break
        finally:
            model.train(was)
        x = torch.cat(inputs) if all(i is not None for i in inputs) else None
        return torch.cat(outs), torch.cat(targets), x

    def _is_classification(self, out: torch.Tensor, target: torch.Tensor | None = None) -> bool:
        task = str(self._info().get("task", ""))
        if task in ("classification", "regression"):
            return task == "classification"
        if target is not None:
            return not target.is_floating_point() and out.dim() == target.dim() + 1
        return out.dim() == 2 and out.shape[-1] > 1

    def calibrate(self, data: Any = None) -> dict[str, Any]:
        """Stellt Temperatur, Schwelle und Conformal-Grenze auf Validierungsdaten ein (``project.inference``).

        Ergebnis: Kalibrierungsfehler (ECE) vorher/nachher, Temperatur, Schwelle, Conformal-Abdeckung.
        """
        from ..analysis.inference import best_threshold, conformal_quantile, conformal_scores, fit_temperature
        from ..training.metrics import METRICS, target_inverse
        from ..training.paradigms import is_segmentation

        ic = self.config.inference
        paradigm = self.config.training.paradigm.name
        if paradigm != "supervised":
            raise ConfigError(f"Kalibrierung gibt es für überwachtes Lernen (Klassifikation/Regression) – nicht für "
                              f"das Paradigma '{paradigm}'.")
        out, target, _ = self._outputs(self._eval_data(data))
        if is_segmentation(out, target):                 # je Pixel kalibrieren
            out, target = out.permute(0, 2, 3, 1).reshape(-1, out.shape[1]), target.reshape(-1)
        result: dict[str, Any] = {}
        self._snapshot()
        if self._is_classification(out, target) and out.dim() == 2:
            ece = METRICS.get("ece").factory(METRICS.get("ece").config_cls())
            result["ece_vorher"] = ece(out, target)
            t = fit_temperature(out, target)
            ic.temperature = t
            scaled = out / t
            result.update(temperatur=t, ece_nachher=ece(scaled, target))
            if ic.optimize_threshold != "keine" and out.shape[1] == 2:
                ic.threshold = best_threshold(scaled.softmax(-1)[:, 1], target, ic.optimize_threshold)
                result["schwelle"] = ic.threshold
            if ic.conformal_alpha:
                ic.conformal_q = conformal_quantile(conformal_scores(scaled, target, True), ic.conformal_alpha)
                result["conformal_q"] = ic.conformal_q
        else:
            inverse = target_inverse(self._info().get("target_transform"))
            pred, tgt = inverse(out, target) if inverse else (out, target)
            if ic.conformal_alpha:
                ic.conformal_q = conformal_quantile(conformal_scores(pred, tgt, False), ic.conformal_alpha)
                result["intervall_halbbreite"] = ic.conformal_q
        if self._verbose():
            print("  Kalibrierung: " + "  ".join(f"{k}={v:.4g}" for k, v in result.items()))
        self.last_calibration = dict(result)
        return result

    def _forward_fn(self, execution: bool = False) -> Any:
        """Vorwärtsfunktion für Vorhersagen. ``execution=True``: mit der Umsetzung (``execution.*``) – für reine
        Vorhersagen; Analysen (Erklärungen, Robustheit, Wichtigkeit) und MC-Dropout rechnen direkt am Modell."""
        from ..training.paradigms import main_output

        model = self._ensure_model()
        e = self.config.execution
        if not execution or (e.backend == "eager" and e.device == "auto" and e.precision == "wie_einstellung"):
            device = self._device()

            def forward(x: Any) -> torch.Tensor:
                if isinstance(x, dict):                     # z. B. Texte: {"inputs", "attention_mask"}
                    x = to_device(x, device)
                    return main_output(call_model(model, x["inputs"], attention_mask=x.get("attention_mask"))).float()
                return main_output(call_model(model, x.to(device) if isinstance(x, torch.Tensor) else x)).float()

            return forward
        from ..inference.runtime import execution_precision
        from .usage import _param_device

        runtime = self._runtime()
        exec_model = runtime.base_model(self, model)          # Aufrufer schalten den Eval-Modus
        exec_model.eval()
        device = _param_device(exec_model)

        def run(m: Any) -> Any:
            def inner(x: Any) -> torch.Tensor:
                if isinstance(x, dict):
                    return main_output(call_model(m, x["inputs"], attention_mask=x.get("attention_mask"))).float()
                return main_output(call_model(m, x)).float()
            return inner

        def forward_exec(x: Any) -> torch.Tensor:
            x = to_device(x, device) if isinstance(x, dict) else (x.to(device) if isinstance(x, torch.Tensor) else x)
            with execution_precision(self, device):
                return runtime.call(self, exec_model, run, x).float()

        return forward_exec

    @torch.no_grad()
    def _samples(self, inputs: torch.Tensor) -> torch.Tensor:
        """Ausgaben ``[S, N, …]`` (S = 1 ohne Unsicherheitsschätzung)."""
        from ..analysis.inference import sample_outputs

        from ..inference.runtime import execution_threads

        ic = self.config.inference
        model = self._ensure_model()
        was = model.training
        model.eval()
        try:
            if ic.uncertainty == "keine":
                with execution_threads(self):
                    return self._forward_fn(execution=True)(inputs).unsqueeze(0).cpu()
            mc = ic.uncertainty in ("mc_dropout", "beides")          # braucht das Modell selbst (Dropout an)
            return sample_outputs(model, self._forward_fn(execution=not mc), inputs, ic.uncertainty, ic.samples,
                                  ic.tta_transforms,
                                  ic.tta_noise).cpu()
        finally:
            model.train(was)

    def predict_proba(self, inputs: torch.Tensor) -> torch.Tensor:
        """Kalibrierte Klassenwahrscheinlichkeiten ``[N, K]`` (Temperatur, MC-Dropout/TTA laut ``inference``)."""
        s = self._samples(inputs)
        return (s / self.config.inference.temperature).softmax(-1).mean(0)

    def predict_labels(self, inputs: torch.Tensor, names: bool = True) -> list:
        """Lesbare Vorhersagen: Klassennamen (mit Schwelle und Enthaltung ``'unsicher'``) bzw. Zahlen in echten
        Einheiten (Rückrechnung der Ziel-Skalierung)."""
        return self.predict_with_uncertainty(inputs, names)["vorhersage"]

    def predict_with_uncertainty(self, inputs: torch.Tensor, names: bool = True) -> dict[str, Any]:
        """Vorhersage + Sicherheit: Wahrscheinlichkeit, Entropie, Streuung (MC-Dropout/TTA), Conformal-Menge
        bzw. -Intervall – gemäß ``project.inference``."""
        from ..analysis.inference import entropy, prediction_sets
        from ..training.metrics import target_inverse

        ic = self.config.inference
        s = self._samples(inputs)
        info = self._info()
        label_names = info.get("label_names") if names else None
        if info.get("task") == "segmentation" and s.dim() == 5:      # [S, N, C, H, W] → Klassenkarte je Pixel
            probs = (s / ic.temperature).softmax(2).mean(0)
            conf, idx = probs.max(1)
            out = {"vorhersage": idx, "wahrscheinlichkeit": conf, "wahrscheinlichkeiten": probs,
                   "klassen": label_names, "entropie": entropy(probs.movedim(1, -1))}
            if ic.abstain_below is not None:
                out["unsicher"] = conf < ic.abstain_below
            return out
        if self._is_classification(s[0]):
            probs = (s / ic.temperature).softmax(-1)
            mean = probs.mean(0)
            conf, idx = mean.max(-1)
            if ic.threshold is not None and mean.shape[-1] == 2:
                idx = (mean[:, 1] >= ic.threshold).long()
                conf = mean.gather(1, idx[:, None]).squeeze(1)
            labels: list = [label_names[i] if label_names and i < len(label_names) else i for i in idx.tolist()]
            if ic.abstain_below is not None:
                labels = [lab if float(c) >= ic.abstain_below else "unsicher" for lab, c in zip(labels, conf)]
            out = {"vorhersage": labels, "wahrscheinlichkeit": conf, "wahrscheinlichkeiten": mean,
                   "entropie": entropy(mean)}
            if s.shape[0] > 1:
                out["streuung"] = probs.std(0).gather(1, idx[:, None]).squeeze(1)
            if ic.conformal_q is not None:
                sets = prediction_sets(mean, ic.conformal_q)
                out["menge"] = [[label_names[i] if label_names and i < len(label_names) else i for i in m]
                                for m in sets]
            return out
        inverse = target_inverse(info.get("target_transform"))
        values = s.mean(0)
        spread = s.std(0) if s.shape[0] > 1 else None
        if inverse is not None:
            values = inverse(values, values)[0]
            if spread is not None:
                spread = (inverse(s, s)[0]).std(0)
        flat = values.reshape(values.shape[0], -1)
        out = {"vorhersage": [float(v[0]) if v.numel() == 1 else v.tolist() for v in flat], "werte": values}
        if spread is not None:
            out["streuung"] = spread
        if ic.conformal_q is not None:
            out["intervall"] = (values - ic.conformal_q, values + ic.conformal_q)
        return out

    def explain_prediction(self, inputs: torch.Tensor, target: Any = None, method: str = "auto",
                           index: int = 0) -> Any:
        """Warum diese Vorhersage? Wichtigkeit jedes Merkmals/Tokens/Bildbereichs für das Beispiel ``index``.

        ``method``: auto | gradient | integrated_gradients | occlusion. ``target``: Klasse (Index oder Name).
        """
        from ..analysis.explain import METHODS, Explanation, gradient_x_input, integrated_gradients, occlusion

        if method not in METHODS:
            raise ConfigError(f"Unbekannte Methode '{method}'. Erlaubt: {', '.join(METHODS)}.")
        x = inputs[index:index + 1] if inputs.dim() > 1 else inputs.unsqueeze(0)
        info = self._info()
        label_names = info.get("label_names") or []
        if isinstance(target, str):
            if target not in label_names:
                raise ConfigError(f"Klasse '{target}' unbekannt. Klassen: {label_names}.")
            target = label_names.index(target)
        tokens = not x.is_floating_point()
        if method == "auto":
            method = "occlusion" if tokens else ("integrated_gradients" if x.dim() == 2 else "gradient")
        model = self._ensure_model()
        was = model.training
        model.eval()
        forward = self._forward_fn()
        try:
            fn = {"gradient": gradient_x_input, "integrated_gradients": integrated_gradients,
                  "occlusion": occlusion}[method]
            attr = fn(forward, x.to(self._device()), target).cpu()
            with torch.no_grad():
                out = forward(x)
        finally:
            model.train(was)
        if tokens:
            tok = info.get("tokenizer")
            ids = x[0].tolist()
            names = [f"{i}:{tok.itos[t] if tok is not None and t < len(tok.itos) else t}" for i, t in enumerate(ids)]
        else:
            names = list(info.get("features") or [])
        pred_idx = int(out[0].argmax()) if out.dim() == 2 and out.shape[-1] > 1 else None
        shown = (label_names[pred_idx] if pred_idx is not None and pred_idx < len(label_names) else pred_idx) \
            if pred_idx is not None else [round(v, 4) for v in out[0].reshape(-1).tolist()][:4]
        tgt_name = (label_names[target] if isinstance(target, int) and target < len(label_names) else target)
        return Explanation(method, attr, names, shown, tgt_name)

    def feature_importance(self, data: Any = None, metric: str | None = None, repeats: int = 3) -> Any:
        """Globale Merkmals-Wichtigkeit per Permutation auf Validierungsdaten (welche Spalten zählen wirklich?)."""
        from ..analysis.explain import permutation_importance
        from ..core import ComponentSpec
        from ..training.metrics import direction

        out, target, x = self._outputs(self._eval_data(data))
        if x is None or not x.is_floating_point() or x.dim() != 2:
            raise ConfigError("feature_importance braucht Tabellen-Eingaben [N, Merkmale] – für Bilder/Texte "
                              "explain_prediction(…) verwenden.")
        cls = self._is_classification(out, target)
        metric = metric or ("balanced_accuracy" if cls else "mae")
        fn = ComponentSpec.from_value("metric", metric).build()
        forward = self._forward_fn()
        model = self._ensure_model()
        was = model.training
        model.eval()
        try:
            with torch.no_grad():
                imp = permutation_importance(lambda xx: fn(forward(xx).cpu(), target), x, direction(metric) == "max",
                                             self._info().get("features"), repeats, metric=metric)
        finally:
            model.train(was)
        return imp

    def fairness_report(self, groups: Any, data: Any = None, positive_class: int = 1) -> Any:
        """Fairness je Gruppe (Genauigkeit, Positiv-Rate, TPR/FPR, Disparate Impact).

        ``groups``: Gruppe je Beispiel (Liste/Tensor) oder Name einer Merkmalsspalte (CSV, z. B. ``'geschlecht'``).
        Ohne ``data``: Testmenge, sonst Validierung.
        """
        from ..analysis.fairness import fairness_report, groups_from_features

        out, target, x = self._outputs(self._eval_data(data, prefer_test=True))
        if not self._is_classification(out, target):
            raise ConfigError("Der Fairness-Bericht ist für Klassifikation gedacht.")
        names = None
        if isinstance(groups, str):
            if x is None or x.dim() != 2:
                raise ConfigError("Gruppen als Spaltenname gehen nur bei Tabellen-Daten.")
            groups, names = groups_from_features(x, list(self._info().get("features") or []), groups)
        pred = out.argmax(-1)
        ic = self.config.inference
        if ic.threshold is not None and out.shape[-1] == 2:
            pred = ((out / ic.temperature).softmax(-1)[:, 1] >= ic.threshold).long()
        self.last_fairness = fairness_report(pred, target, groups, positive_class, names)
        return self.last_fairness

    def baseline(self, data: Any = None) -> dict[str, float]:
        """Vergleich mit einer **einfachen Basis**: häufigste Klasse bzw. Mittelwert der Trainingsziele.

        Ein Modell, das die Basis nicht deutlich schlägt, hat nichts gelernt (oder die Metrik ist ungeeignet).
        """
        from ..training.metrics import auto_specs, compute_metrics, task_of
        from ..training.paradigms import is_segmentation

        out, target, _ = self._outputs(self._eval_data(data))
        if is_segmentation(out, target):
            out, target = out.permute(0, 2, 3, 1).reshape(-1, out.shape[1]), target.reshape(-1)
        task = task_of(out, target)
        train_targets = None
        try:
            from ..training.data_utils import as_dataset, class_labels

            train = self.data().train
            train_targets = class_labels(as_dataset(train)) if task == "klassifikation" else \
                (train.get("targets") if isinstance(train, dict) else None)
        except Exception:  # noqa: BLE001 - ohne Trainingsdaten: Validierung als Bezug
            pass
        if task == "klassifikation":
            ref = train_targets if train_targets is not None else target.reshape(-1)
            ref = ref[ref >= 0]
            majority = int(torch.bincount(ref.long()).argmax())
            const = torch.full_like(out, -10.0)
            const[..., majority] = 10.0
        else:
            ref = train_targets if isinstance(train_targets, torch.Tensor) and train_targets.shape[1:] == \
                target.shape[1:] else target
            const = ref.float().mean(0, keepdim=True).expand_as(target).reshape(out.shape) \
                if target.numel() == out.numel() else torch.zeros_like(out)
        if task == "regression":                       # in echten Einheiten (Ziel-Skalierung zurückrechnen)
            from ..training.metrics import target_inverse

            inverse = target_inverse(self._info().get("target_transform"))
            if inverse is not None:
                const, _ = inverse(const, target)
                out, target = inverse(out, target)
        base = compute_metrics(auto_specs(task), const, target, prefix="basis_")
        model = compute_metrics(auto_specs(task), out, target, prefix="modell_")
        result = {**base, **model}
        self.last_baseline = result
        if self._verbose():
            print("  Basis vs. Modell: " + "  ".join(f"{k}={v:.4g}" for k, v in result.items()))
        return result

    def error_analysis(self, data: Any = None, top: int = 10) -> dict[str, Any]:
        """Fehleranalyse: Konfusionsmatrix, Präzision/Trefferquote je Klasse und die sichersten Fehlgriffe
        (Klassifikation) bzw. die größten Fehler (Regression) – mit Index zum Nachschauen."""
        out, target, _ = self._outputs(self._eval_data(data))
        names = self._info().get("label_names")
        if self._is_classification(out, target) and out.dim() == 2:
            probs = (out / self.config.inference.temperature).softmax(-1)
            pred = probs.argmax(-1)
            k = out.shape[-1]
            cm = torch.bincount(target.long() * k + pred, minlength=k * k).reshape(k, k)
            per_class = {}
            for c in range(k):
                tp, fp, fn = int(cm[c, c]), int(cm[:, c].sum() - cm[c, c]), int(cm[c].sum() - cm[c, c])
                per_class[names[c] if names and c < len(names) else c] = {
                    "praezision": tp / max(1, tp + fp), "trefferquote": tp / max(1, tp + fn), "anzahl": int(cm[c].sum())}
            wrong = (pred != target).nonzero().flatten()
            conf = probs[wrong].max(-1).values
            order = wrong[conf.argsort(descending=True)][:top]
            label = (lambda i: names[i] if names and i < len(names) else i)
            worst = [{"index": int(i), "richtig": label(int(target[i])), "vorhergesagt": label(int(pred[i])),
                      "sicherheit": float(probs[i].max())} for i in order]
            return {"konfusionsmatrix": cm.tolist(), "klassen": names, "je_klasse": per_class,
                    "sicherste_fehler": worst, "fehlerquote": float((pred != target).float().mean())}
        err = (out.reshape(out.shape[0], -1).float() - target.reshape(target.shape[0], -1).float()).abs().mean(1)
        order = err.argsort(descending=True)[:top]
        return {"groesste_fehler": [{"index": int(i), "fehler": float(err[i])} for i in order],
                "mittlerer_fehler": float(err.mean())}

    def robustness_report(self, data: Any = None, epsilons: list[float] | None = None, metric: str | None = None,
                          methods: tuple[str, ...] = ("rauschen", "fgsm", "pgd"), limit: int = 512) -> Any:
        """Wie stark leidet die Qualität unter Rauschen und gezielten Angriffen (FGSM/PGD)?

        ``epsilons``: Störstärken relativ zur Standardabweichung der Eingaben (Standard 0.01, 0.05, 0.1).
        """
        from ..analysis.robustness import robustness_report
        from ..core import ComponentSpec
        from ..training.paradigms import auto_loss

        out, target, x = self._outputs(self._eval_data(data), limit)
        if x is None or not x.is_floating_point():
            raise ConfigError("Robustheitsprüfung braucht Zahlen-Eingaben (Tabellen, Bilder, Signale).")
        from ..training.paradigms import is_segmentation

        cls = self._is_classification(out, target)
        metric = metric or ("iou" if is_segmentation(out, target) else "accuracy" if cls else "mae")
        fn = ComponentSpec.from_value("metric", metric).build()
        forward = self._forward_fn()
        model = self._ensure_model()
        was = model.training
        model.eval()
        device = self._device()
        try:
            self.last_robustness = robustness_report(lambda xx: forward(xx).cpu(), lambda o, y: auto_loss(o, y),
                                                     lambda o, y: fn(o, y), x.to(device), target,
                                                     epsilons or [0.01, 0.05, 0.1], metric, methods)
            return self.last_robustness
        finally:
            model.train(was)

    def select_for_labeling(self, pool: Any, n: int = 20, strategy: str = "unsicherheit") -> Any:
        """Active Learning: welche unbeschrifteten Beispiele sollten Menschen als Nächstes beschriften?

        ``pool``: Eingaben (Tensor) oder dict mit ``inputs``. Strategien: unsicherheit, marge, entropie, vielfalt,
        zufall. Mit ``inference.uncertainty = 'mc_dropout'`` fließt auch die Modell-Unsicherheit ein.
        """
        from ..workflow.active import STRATEGIES, Selection, select

        if strategy not in STRATEGIES:
            raise ConfigError(f"Unbekannte Strategie '{strategy}'. Erlaubt: {', '.join(STRATEGIES)}.")
        x = pool["inputs"] if isinstance(pool, dict) else pool
        probs = self.predict_proba(x)
        idx, scores = select(probs, n, strategy, features=probs, seed=self.config.training.seed or 0)
        names = self._info().get("label_names")
        preds = [names[i] if names and i < len(names) else i for i in probs[idx].argmax(-1).tolist()]
        return Selection(strategy, idx, scores, preds)

    def pseudo_label(self, unlabeled: Any, threshold: float = 0.95, rounds: int = 1) -> dict[str, Any]:
        """Semi-überwachtes Lernen (Self-Training): sichere Vorhersagen auf unbeschrifteten Daten als Labels
        übernehmen und mittrainieren – ``rounds`` Runden. Erst normal trainieren, dann aufrufen.
        """
        from torch.utils.data import ConcatDataset

        from ..training.data_utils import DictDataset, as_dataset
        from ..workflow.active import pseudo_labels

        if self.trainer is None:
            raise ConfigError("Erst mit den beschrifteten Daten trainieren (train), dann pseudo_label().")
        x = unlabeled["inputs"] if isinstance(unlabeled, dict) else unlabeled
        labeled = self._hold_out_test(self.data().train)
        val = self.trainer.val_data
        report: dict[str, Any] = {"runden": []}
        for r in range(rounds):
            mask, labels = pseudo_labels(self.predict_proba(x), threshold)
            n = int(mask.sum())
            if n == 0:
                self._note(f"Pseudo-Labeling Runde {r + 1}: keine Vorhersage über der Schwelle {threshold}.")
                break
            extra = DictDataset({"inputs": x[mask].cpu(), "targets": labels[mask].cpu()})
            self._train_once(ConcatDataset([as_dataset(labeled), extra]), val, hold_out_test=False)
            metrics = self.trainer.evaluate(val) if val is not None else {}
            report["runden"].append({"runde": r + 1, "uebernommen": n, "anteil": n / len(x), **metrics})
            self._note(f"Pseudo-Labeling Runde {r + 1}: {n} von {len(x)} Beispielen übernommen.")
        return report

    def predict_raw(self, records: Any) -> dict[str, Any]:
        """Vorhersage aus **Rohdaten** – vorverarbeitet genau wie im Training (auch nach ``load`` ohne die Daten):

        Tabellen: Zeilen als dicts ``{spalte: wert}`` (oder Listen in Spaltenreihenfolge); Texte: Strings;
        Bilder/Audio: Dateipfade oder ``bytes``; sonst Tensoren. Ergebnis wie ``predict_with_uncertainty``.
        """
        from ..data.artifacts import kind_of, prepare_raw

        info = self._info()
        kind = kind_of(info)
        if kind in ("anweisung", "sprachmodell"):
            raise ConfigError("Für Sprachmodelle ask(frage) bzw. generate(prompt) verwenden.")
        try:
            x = prepare_raw(info, records)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        return self.predict_with_uncertainty(x)

    def model_card(self, path: str | Path | None = None) -> str:
        """Modellkarte (Markdown): Zweck, Modell, Daten, Training, Ergebnisse (Validierung, Test, Kalibrierung,
        Fairness, Robustheit), Grenzen, Nutzung, Umgebung. Mit ``path`` zusätzlich als Datei."""
        from ..analysis.modelcard import model_card

        text = model_card(self)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def serve(self, host: str | None = None, port: int | None = None, api_key: str | None = None) -> None:
        """HTTP-Server starten (``deployment.server``): /vorhersage, /frage, /generieren, /info – siehe ui.serve."""
        from ..ui.serve import serve

        self._ensure_model()
        serve(self, host=host, port=port, api_key=api_key)
