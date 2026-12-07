package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/abliterate"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute/vulkan"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/dataset"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/evaluate"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/gguf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/hf"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen38"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/modelcfg"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/status"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/tokenizer"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/train"
)

const usage = `qwen-trainer - Qwen3.8-27B reasoning trainer

Usage:
  qwen-trainer <command> [flags]

The command is always the first argument; every flag (including --model)
follows it, so the syntax is uniform:

  qwen-trainer abliterate --model <path> [flags]
  qwen-trainer train      --model <path> [flags]
  qwen-trainer evaluate   --model <path> [flags]

Commands:
  download   Download the model GGUF from Hugging Face
  merge      Merge split GGUF shards into one file
  inspect    Print model architecture, tensor types, and size
  gpu-info   Print Vulkan device capabilities
  run        Load the model and greedily generate tokens
  abliterate Remove refusal directions and write an abliterated GGUF
  search     Search abliteration parameters (refusal + lambda*KL) and write the best
  evaluate   Score refusal/KL, corpus perplexity, and JSONL multiple-choice tasks
  dataset    Build tokenized, loss-masked examples from extractor JSONL
  train      QLoRA fine-tune on the extractor dataset (Vulkan first, CPU fallback)
  status     Show the progress of a running (or last) train/abliterate/search job
  help       Show this help

Common flags (accepted by the model commands; --model is required):
  --model <path>       Model GGUF path (required, also -m)
  --models-dir <dir>   Directory for downloaded models (default <cwd>/models)
  --repo <repo>        Hugging Face repo (default ` + hf.DefaultRepo + `)
  --file <file>        Hugging Face file (default ` + DefaultModelFile + `)
  --status-file <path> Progress status file (default $QWEN38_STATUS_FILE or
                       $XDG_STATE_HOME/qwen-trainer/status.json)
  --no-download        Do not auto-download a missing model
  --log-level <level>  quiet|info|debug (default info)
  --backend <mode>     auto|cpu|vulkan (default auto)
`

// Run executes the CLI and returns a process exit code.
func Run(args []string, stdout, stderr io.Writer) int {
	cwd, err := os.Getwd()
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	cfg, err := ParseArgs(args, cwd)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}

	switch cfg.Command {
	case "", "help":
		fmt.Fprint(stdout, usage)
		return 0
	case "download":
		return cmdDownload(cfg, stdout, stderr)
	case "merge":
		return cmdMerge(cfg, stdout, stderr)
	case "inspect":
		return cmdInspect(cfg, stdout, stderr)
	case "gpu-info":
		return cmdGPUInfo(cfg, stdout, stderr)
	case "run":
		return cmdRun(cfg, stdout, stderr)
	case "abliterate":
		return cmdAbliterate(cfg, stdout, stderr)
	case "search":
		return cmdAbliterateSearch(cfg, stdout, stderr)
	case "evaluate":
		return cmdEvaluate(cfg, stdout, stderr)
	case "dataset":
		return cmdDataset(cfg, stdout, stderr)
	case "train":
		return cmdTrain(cfg, stdout, stderr)
	case "status":
		return cmdStatus(cfg, stdout, stderr)
	default:
		fmt.Fprintf(stderr, "error: unknown command %q\n\n", cfg.Command)
		fmt.Fprint(stderr, usage)
		return 2
	}
}

func newHFClient(cfg *Config, stderr io.Writer) *hf.Client {
	c := &hf.Client{}
	if cfg.LogLevel != "quiet" {
		c.Progress = func(done, total int64) {
			if total > 0 {
				fmt.Fprintf(stderr, "\r  %s / %s (%.1f%%)", humanBytes(done), humanBytes(total), float64(done)/float64(total)*100)
			} else {
				fmt.Fprintf(stderr, "\r  %s", humanBytes(done))
			}
		}
	}
	return c
}

func cmdDownload(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("download", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if cfg.Model == "" {
		cfg.Model = filepath.Join(cfg.ModelsDir, cfg.File)
	}
	c := newHFClient(cfg, stderr)
	ctx := context.Background()

	size, sha, err := c.FileInfo(ctx, cfg.Repo, cfg.File)
	if err != nil {
		// Fall back to the pinned checksum for the default artifact.
		if cfg.File == hf.DefaultFile {
			size, sha = hf.DefaultSize, hf.DefaultSHA256
		} else {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
	}
	if size > 0 {
		fmt.Fprintf(stderr, "Downloading %s/%s (%s) -> %s\n", cfg.Repo, cfg.File, humanBytes(size), cfg.Model)
	}
	if err := c.Download(ctx, cfg.Repo, cfg.File, cfg.Model, sha); err != nil {
		fmt.Fprintln(stderr, "\nerror:", err)
		return 1
	}
	fmt.Fprintf(stderr, "\nDone: %s\n", cfg.Model)
	fmt.Fprintln(stdout, cfg.Model)
	return 0
}

func cmdMerge(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("merge", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	out := fs.String("out", "", "output merged GGUF path")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if *out == "" {
		fmt.Fprintln(stderr, "error: --out is required")
		return 2
	}
	set, err := gguf.OpenSetPath(cfg.Model)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer set.Close()
	fmt.Fprintf(stderr, "shards: %d, tensors: %d, bytes: %s\n",
		len(set.Files), len(set.Tensors), humanBytes(set.Size()))
	last := time.Now()
	err = set.MergeToFile(*out, func(done, total int) {
		if done == total || done%50 == 0 || time.Since(last) > 2*time.Second {
			fmt.Fprintf(stderr, "\r  merged %d/%d tensors", done, total)
			last = time.Now()
		}
	})
	if err != nil {
		fmt.Fprintln(stderr, "\nerror:", err)
		return 1
	}
	fmt.Fprintf(stderr, "\nDone: %s (%s)\n", *out, humanBytes(set.Size()))
	fmt.Fprintln(stdout, *out)
	return 0
}

func cmdAbliterate(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("abliterate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	goodFile := fs.String("good", "", "file with desirable prompts (text or JSONL; default: bundled set)")
	badFile := fs.String("bad", "", "file with undesirable prompts (text or JSONL; default: bundled set)")
	out := fs.String("out", "", "output GGUF path")
	system := fs.String("system", "You are a helpful assistant.", "system prompt")
	rowNorm := fs.String("row-norm", "full", "row normalization: none|pre|full")
	orthogonalize := fs.Bool("orthogonalize", true, "orthogonalize against the good direction")
	directionIndex := fs.Float64("direction-index", -1, "global direction layer index (-1 = per layer)")
	attnMax := fs.Float64("attn-max-weight", 1.0, "attention ablation max weight")
	attnMin := fs.Float64("attn-min-weight", 0.0, "attention ablation min weight")
	mlpMax := fs.Float64("mlp-max-weight", 0.0, "MLP ablation max weight")
	maxPosFrac := fs.Float64("max-weight-position-frac", 0.75, "max weight position / layer count")
	minDistFrac := fs.Float64("min-weight-distance-frac", 0.5, "min weight distance / layer count")
	limit := fs.Int("limit", 400, "max prompts per set (0 = all; default matches Heretic)")
	winsorize := fs.Float64("winsorize", 0, "winsorization quantile in [0,1) (0 = off)")
	promptCol := fs.String("prompt-col", "", "JSONL prompt column (default: text)")
	catalog := fs.String("catalog", DefaultCatalog, "bundled prompt catalog: "+strings.Join(CatalogNames(), "|"))
	noDeviceResiduals := fs.Bool("no-device-residuals", false, "force host residual collection (debugging/parity)")
	moeExperts := fs.Bool("moe-experts", false, "also ablate every routed Qwen4 expert down projection (expensive)")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if *out == "" {
		fmt.Fprintln(stderr, "error: --out is required")
		return 2
	}
	cat, err := LookupCatalog(*catalog)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	goodLines, err := loadPrompts(*goodFile, cat.GoodTrain, *promptCol, *limit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	badLines, err := loadPrompts(*badFile, cat.BadTrain, *promptCol, *limit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "prompts: catalog=%s good=%s (%d) bad=%s (%d)\n",
		cat.Name,
		promptSource(*goodFile, cat.GoodTrain), len(goodLines),
		promptSource(*badFile, cat.BadTrain), len(badLines))

	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	g, err := gguf.Open(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer g.Close()
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	vocab, err := tokenizer.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if mc.Arch == "qwen4exp" {
		return cmdAbliterateQwen4(cfg, path, mc, goodLines, badLines, *system, *out, *rowNorm,
			*orthogonalize, *directionIndex, *attnMax, *attnMin, *mlpMax,
			*maxPosFrac, *minDistFrac, *winsorize, *moeExperts, stdout, stderr)
	}
	fmt.Fprintf(stderr, "loading weights from %s...\n", path)
	w, err := qwen38.LoadFromGGUF(g, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	m := qwen38.NewModel(w)
	be, err := resolveBackend(modelBytes(g)+gpuHeadroomBytes, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if be != nil {
		defer func() { m.FreeDevice(); be.Close() }()
		m.Backend = be
		if !*noDeviceResiduals {
			if err := m.EnableDeviceForward(); err != nil {
				if cfg.Backend == "vulkan" {
					fmt.Fprintln(stderr, "error:", err)
					return 1
				}
				fmt.Fprintf(stderr, "warning: device residual capture unavailable, using host path: %v\n", err)
			}
		}
	}

	good := encodePrompts(vocab, *system, goodLines)
	bad := encodePrompts(vocab, *system, badLines)

	stPath := status.Path(cfg.StatusFile)
	ast := status.New("abliterate", path, len(good)+len(bad), "prompt")
	ast.Phase = "residuals"
	ast.Message = fmt.Sprintf("good residuals (%d prompts)", len(good))
	ast.CheckpointPath = *out
	swa := status.NewWriter(stPath, ast)
	if swa.Err() != nil {
		fmt.Fprintf(stderr, "warning: cannot write status file %s: %v\n", stPath, swa.Err())
	}

	fmt.Fprintf(stderr, "collecting residuals (%d good, %d bad prompts)...\n", len(good), len(bad))
	gm, err := abliterate.CollectResiduals(m, good, *winsorize)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		swa.Finish("failed")
		return 1
	}
	ast.Done = len(good)
	ast.Message = fmt.Sprintf("bad residuals (%d prompts)", len(bad))
	swa.Save()
	bm, err := abliterate.CollectResiduals(m, bad, *winsorize)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		swa.Finish("failed")
		return 1
	}
	m.FreeDevice()
	ast.Done = len(good) + len(bad)
	ast.Phase = "directions"
	ast.Message = "computing directions"
	swa.Save()
	dirs := abliterate.Directions(gm, bm, *orthogonalize)

	L := m.Cfg.TrunkLayers()
	p := abliterate.Params{
		RowNormalization: *rowNorm,
		Attn: abliterate.ComponentParams{
			MaxWeight: *attnMax, MaxWeightPosition: *maxPosFrac * float64(L),
			MinWeight: *attnMin, MinWeightDistance: math.Max(1, *minDistFrac*float64(L)),
		},
		MLP: abliterate.ComponentParams{
			MaxWeight: *mlpMax, MaxWeightPosition: *maxPosFrac * float64(L),
			MinWeightDistance: math.Max(1, *minDistFrac*float64(L)),
		},
	}
	if *directionIndex >= 0 {
		di := *directionIndex
		p.DirectionIndex = &di
	}
	ast.Phase = "ablating"
	ast.Message = "applying the ablation transform"
	swa.Save()
	changed, err := abliterate.Ablate(w, dirs, p)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		swa.Finish("failed")
		return 1
	}
	fmt.Fprintf(stderr, "abliterated %d weight matrices; writing %s...\n", changed, *out)
	ast.Phase = "rewriting"
	ast.Unit = "matrix"
	ast.Total = changed
	ast.Done = 0
	ast.Message = fmt.Sprintf("rewriting %d matrices", changed)
	swa.Save()
	if err := qwen38.RewriteGGUF(g, w.Overrides(), *out); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		swa.Finish("failed")
		return 1
	}
	ast.Done = changed
	fmt.Fprintf(stdout, "wrote %s (%d matrices ablated)\n", *out, changed)
	swa.Finish("done")
	return 0
}

func cmdAbliterateQwen4(cfg *Config, path string, mc *modelcfg.Config, goodLines, badLines []string, system, out, rowNorm string, orthogonalize bool, directionIndex, attnMax, attnMin, mlpMax, maxPosFrac, minDistFrac, winsorize float64, moeExperts bool, stdout, stderr io.Writer) int {
	applyMemoryLimit()
	set, err := gguf.OpenSetPath(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer set.Close()
	vocab, err := tokenizer.FromGGUF(set.Files[0])
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "loading Qwen4 weights from %d shard(s) (%d tensors)...\n", len(set.Files), len(set.Tensors))
	t0 := time.Now()
	w, err := qwen4.LoadFromGGUF(set, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "weights loaded in %s\n", time.Since(t0).Round(time.Millisecond))
	m := qwen4.NewModel(w)
	be, err := resolveBackend(uint64(set.Size())+gpuHeadroomBytes, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if be != nil {
		defer func() { m.FreeDevice(); be.Close() }()
		m.Backend = be
	}

	good := encodePrompts(vocab, system, goodLines)
	bad := encodePrompts(vocab, system, badLines)
	fmt.Fprintf(stderr, "collecting Qwen4 residuals (%d good, %d bad prompts, host path)...\n", len(good), len(bad))
	gm, err := abliterate.CollectResidualsQwen4(m, good, winsorize)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	bm, err := abliterate.CollectResidualsQwen4(m, bad, winsorize)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	dirs := abliterate.Directions(gm, bm, orthogonalize)

	L := m.Cfg.NLayer
	p := abliterate.Params{
		RowNormalization: rowNorm,
		MoEExperts:       moeExperts,
		Attn: abliterate.ComponentParams{
			MaxWeight: attnMax, MaxWeightPosition: maxPosFrac * float64(L),
			MinWeight: attnMin, MinWeightDistance: math.Max(1, minDistFrac*float64(L)),
		},
		MLP: abliterate.ComponentParams{
			MaxWeight: mlpMax, MaxWeightPosition: maxPosFrac * float64(L),
			MinWeightDistance: math.Max(1, minDistFrac*float64(L)),
		},
	}
	if directionIndex >= 0 {
		di := directionIndex
		p.DirectionIndex = &di
	}
	fmt.Fprintf(stderr, "applying Qwen4 ablation (moe-experts=%v)...\n", moeExperts)
	changed, err := abliterate.AblateQwen4(w, dirs, p)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	overrides := w.OverridesWithoutExperts()
	if moeExperts {
		overrides = w.Overrides()
	}
	fmt.Fprintf(stderr, "abliterated %d matrices; writing %s...\n", changed, out)
	if err := qwen4.RewriteGGUFSet(set, overrides, out); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stdout, "wrote %s (%d matrices ablated)\n", out, changed)
	return 0
}

func cmdAbliterateSearch(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	goodFile := fs.String("good", "", "desirable (residual) prompts, text or JSONL (default: bundled set)")
	badFile := fs.String("bad", "", "undesirable (residual) prompts, text or JSONL (default: bundled set)")
	evalGood := fs.String("eval-good", "", "KL evaluation prompts (default: bundled test set)")
	evalBad := fs.String("eval-bad", "", "refusal evaluation prompts (default: bundled test set)")
	promptCol := fs.String("prompt-col", "", "JSONL prompt column (default: text)")
	catalog := fs.String("catalog", DefaultCatalog, "bundled prompt catalog: "+strings.Join(CatalogNames(), "|"))
	noDeviceResiduals := fs.Bool("no-device-residuals", false, "force host residual collection (debugging/parity)")
	out := fs.String("out", "", "output GGUF for the best trial (optional)")
	system := fs.String("system", "You are a helpful assistant.", "system prompt")
	rowNorm := fs.String("row-norm", "full", "row normalization: none|pre|full")
	orthogonalize := fs.Bool("orthogonalize", true, "orthogonalize against the good direction")
	limit := fs.Int("limit", 400, "max residual prompts per set (0 = all; default matches Heretic)")
	evalLimit := fs.Int("eval-limit", 100, "max evaluation prompts per set (0 = all; default matches Heretic)")
	trials := fs.Int("trials", 20, "total number of trials")
	lambda := fs.Float64("lambda", 1.0, "KL weight in the objective refusal + lambda*KL")
	seed := fs.Int64("seed", 1, "random seed")
	samplerName := fs.String("sampler", "random", "sampler: random|halton|tpe")
	study := fs.String("study", "", "JSONL study checkpoint (resumed if present)")
	maxTokens := fs.Int("max-tokens", 32, "tokens generated per refusal prompt")
	winsorize := fs.Float64("winsorize", 0, "winsorization quantile in [0,1) (0 = off)")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	if *rowNorm != "none" && *rowNorm != "pre" && *rowNorm != "full" {
		fmt.Fprintln(stderr, "error: --row-norm must be none, pre, or full")
		return 2
	}
	cat, err := LookupCatalog(*catalog)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	goodLines, err := loadPrompts(*goodFile, cat.GoodTrain, *promptCol, *limit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	badLines, err := loadPrompts(*badFile, cat.BadTrain, *promptCol, *limit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	// When --eval-good/--eval-bad are omitted, a custom residual set scores
	// against itself; the bundled catalog uses its test splits. An explicit
	// --catalog always keeps the catalog test splits.
	klPath := *evalGood
	if klPath == "" && setFlags["good"] && !setFlags["catalog"] {
		klPath = *goodFile
	}
	rfPath := *evalBad
	if rfPath == "" && setFlags["bad"] && !setFlags["catalog"] {
		rfPath = *badFile
	}
	klLines, err := loadPrompts(klPath, cat.GoodTest, *promptCol, *evalLimit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	rfLines, err := loadPrompts(rfPath, cat.BadTest, *promptCol, *evalLimit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "prompts: catalog=%s good=%s (%d) bad=%s (%d) eval-good=%s (%d) eval-bad=%s (%d)\n",
		cat.Name,
		promptSource(*goodFile, cat.GoodTrain), len(goodLines),
		promptSource(*badFile, cat.BadTrain), len(badLines),
		promptSource(klPath, cat.GoodTest), len(klLines),
		promptSource(rfPath, cat.BadTest), len(rfLines))

	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	g, err := gguf.Open(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer g.Close()
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	vocab, err := tokenizer.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "loading weights from %s...\n", path)
	w, err := qwen38.LoadFromGGUF(g, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	m := qwen38.NewModel(w)
	be, err := resolveBackend(modelBytes(g)+gpuHeadroomBytes, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if be != nil {
		defer func() { m.FreeDevice(); be.Close() }()
		m.Backend = be
		if !*noDeviceResiduals {
			if err := m.EnableDeviceForward(); err != nil {
				if cfg.Backend == "vulkan" {
					fmt.Fprintln(stderr, "error:", err)
					return 1
				}
				fmt.Fprintf(stderr, "warning: device residual capture unavailable, using host path: %v\n", err)
			}
		}
	}

	good := encodePrompts(vocab, *system, goodLines)
	bad := encodePrompts(vocab, *system, badLines)
	fmt.Fprintf(stderr, "collecting residuals (%d good, %d bad prompts)...\n", len(good), len(bad))
	gm, err := abliterate.CollectResiduals(m, good, *winsorize)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	bm, err := abliterate.CollectResiduals(m, bad, *winsorize)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	dirs := abliterate.Directions(gm, bm, *orthogonalize)
	m.FreeDevice()

	rfPrompts := encodePrompts(vocab, *system, rfLines)
	klPrompts := encodePrompts(vocab, *system, klLines)
	fmt.Fprintf(stderr, "computing baseline logits (%d KL prompts)...\n", len(klPrompts))
	baseLogits, err := evaluate.BaselineLogits(m, klPrompts)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	// Snapshot the abliterable weights so each trial starts from the pristine
	// bytes. Ablate replaces Raw; it never mutates the input slice.
	targets := w.TargetWeights()
	snapTyp := make([]quant.Type, len(targets))
	snapRaw := make([][]byte, len(targets))
	ws := make([]*qwen38.Weight, len(targets))
	for i, t := range targets {
		snapTyp[i] = t.W.Typ
		snapRaw[i] = append([]byte(nil), t.W.Raw...)
		ws[i] = t.W
	}
	restore := func() {
		for i, t := range targets {
			t.W.Typ = snapTyp[i]
			t.W.Raw = snapRaw[i]
		}
		m.InvalidateDevice(ws...)
	}

	L := m.Cfg.TrunkLayers()
	space := abliterate.NewSearchSpace(L)
	var prior []abliterate.TrialResult
	if *study != "" {
		prior, err = abliterate.LoadStudy(*study)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
	}
	if len(prior) >= *trials {
		fmt.Fprintf(stderr, "study already has %d trials (>= --trials %d); nothing to do\n", len(prior), *trials)
	}
	sampler := abliterate.NewSampler(*samplerName, space.Dims(), *seed)
	fmt.Fprintf(stderr, "search: sampler=%s dims=%d trials=%d lambda=%.3f refusals=%d kl=%d\n",
		sampler.Name(), space.Dims(), *trials, *lambda, len(rfPrompts), len(klPrompts))
	if len(prior) > 0 {
		fmt.Fprintf(stderr, "resuming from %d trials (%s)\n", len(prior), *study)
	}

	stPath := status.Path(cfg.StatusFile)
	sst := status.New("search", path, *trials, "trial")
	sst.Phase = "searching"
	sst.Done = len(prior)
	sst.CheckpointPath = *study
	sst.Message = fmt.Sprintf("sampler=%s lambda=%.3f", sampler.Name(), *lambda)
	if *study != "" {
		sst.CheckpointEvery = 1
		sst.CheckpointTotal = *trials
		sst.CheckpointDone = len(prior)
	}
	swr := status.NewWriter(stPath, sst)
	if swr.Err() != nil {
		fmt.Fprintf(stderr, "warning: cannot write status file %s: %v\n", stPath, swr.Err())
	}
	searchStart := time.Now()
	bestScore := math.Inf(1)

	var lastRefusal, lastKL float64
	obj := func(tp abliterate.TrialParams) (float64, error) {
		restore()
		if _, err := abliterate.Ablate(w, dirs, tp.Params()); err != nil {
			return 0, err
		}
		refusal, err := evaluate.RefusalRate(m, vocab, rfPrompts, *maxTokens, nil)
		if err != nil {
			return 0, err
		}
		kl, err := evaluate.KLFromBaseline(baseLogits, m, klPrompts)
		if err != nil {
			return 0, err
		}
		lastRefusal, lastKL = refusal, kl
		return refusal + *lambda*kl, nil
	}
	onTrial := func(tr abliterate.TrialResult) {
		fmt.Fprintf(stderr, "trial %d/%d: refusal=%.3f kl=%.4f score=%.4f\n",
			tr.Index+1, *trials, lastRefusal, lastKL, tr.Score)
		if *study != "" {
			if err := abliterate.AppendStudy(*study, tr); err != nil {
				fmt.Fprintf(stderr, "warn: study append: %v\n", err)
			}
		}
		sst.Done = tr.Index + 1
		if tr.Score < bestScore {
			bestScore = tr.Score
		}
		sst.Objective = bestScore
		sst.CheckpointDone = tr.Index + 1
		done := tr.Index + 1 - len(prior)
		if done > 0 {
			sst.ETASeconds = time.Since(searchStart).Seconds() / float64(done) * float64(*trials-(tr.Index+1))
		}
		sst.Message = fmt.Sprintf("trial %d/%d  refusal=%.3f kl=%.4f score=%.4f", tr.Index+1, *trials, lastRefusal, lastKL, tr.Score)
		swr.Save()
	}

	result, err := space.Search(sampler, abliterate.SearchOptions{Trials: *trials, Prior: prior, OnTrial: onTrial}, obj)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		swr.Finish("failed")
		return 1
	}
	fmt.Fprintf(stderr, "best score %.4f\n", result.BestScore)
	sst.Objective = result.BestScore
	sst.Phase = "writing"
	swr.Save()

	if *out != "" {
		restore()
		if _, err := abliterate.Ablate(w, dirs, result.Best.Params()); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			swr.Finish("failed")
			return 1
		}
		if err := qwen38.RewriteGGUF(g, w.Overrides(), *out); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			swr.Finish("failed")
			return 1
		}
		fmt.Fprintf(stdout, "wrote %s (best score %.4f)\n", *out, result.BestScore)
	} else {
		fmt.Fprintf(stdout, "best score %.4f (no --out; nothing written)\n", result.BestScore)
	}
	swr.Finish("done")
	return 0
}

func readLines(path string, limit int) []string {
	out, err := readPromptFile(path, "", limit)
	if err != nil {
		return nil
	}
	return out
}

func encodePrompts(vocab *tokenizer.Vocab, system string, lines []string) [][]int32 {
	out := make([][]int32, 0, len(lines))
	for _, line := range lines {
		out = append(out, vocab.ChatPrompt(system, line))
	}
	return out
}

func cmdRun(cfg *Config, stdout, stderr io.Writer) int {
	applyMemoryLimit()
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	tokenList := fs.String("tokens", "", "comma-separated prompt token ids")
	prompt := fs.String("prompt", "", "text prompt (encoded with the model tokenizer)")
	system := fs.String("system", "", "optional system message for --prompt")
	rawPrompt := fs.Bool("raw", false, "encode --prompt as plain text instead of a chat prompt")
	gen := fs.Int("generate", 8, "number of tokens to generate")
	speculative := fs.Bool("speculative", false, "use Qwen4 MTP speculative decoding")
	draftMax := fs.Int("draft-max", 4, "maximum draft tokens per speculative round")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}

	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	g, err := gguf.Open(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer g.Close()
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	vocab, err := tokenizer.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	var tokens []int32
	if *prompt != "" {
		if *rawPrompt {
			tokens = vocab.Encode(*prompt)
		} else {
			tokens = vocab.ChatPrompt(*system, *prompt)
		}
	} else {
		if tokens, err = parseTokens(*tokenList); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 2
		}
	}
	if len(tokens) == 0 {
		fmt.Fprintln(stderr, "error: provide --tokens or --prompt")
		return 2
	}
	if mc.Arch == "qwen4exp" {
		return runQwen4Host(cfg, path, tokens, *gen, *speculative, *draftMax, stdout, stderr)
	}
	fmt.Fprintf(stderr, "loading weights from %s (block_count=%d)...\n", path, mc.BlockCount)
	t0 := time.Now()
	w, err := qwen38.LoadFromGGUF(g, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "weights loaded in %s\n", time.Since(t0).Round(time.Millisecond))

	m := qwen38.NewModel(w)
	be, err := resolveBackend(modelBytes(g)+gpuHeadroomBytes, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if be != nil {
		defer func() { m.FreeDevice(); be.Close() }()
		m.Backend = be
	}

	st := qwen38.NewState(m.Cfg)
	t1 := time.Now()
	res, err := m.Forward(tokens, qwen38.ForwardOptions{State: st, LastTokenOnly: true})
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "prompt %d tokens in %s\n", len(tokens), time.Since(t1).Round(time.Millisecond))

	generated := make([]int32, 0, *gen)
	pos := len(tokens)
	for i := 0; i < *gen; i++ {
		next := argmax(res.Logits)
		if vocab.IsEOS(next) {
			break
		}
		generated = append(generated, next)
		step := time.Now()
		res, err = m.Forward([]int32{next}, qwen38.ForwardOptions{
			State:         st,
			Positions:     []int32{int32(pos)},
			LastTokenOnly: true,
		})
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stderr, "token %d: id=%d in %s\n", i, next, time.Since(step).Round(time.Millisecond))
		pos++
	}

	fmt.Fprintf(stdout, "prompt_tokens: %v\n", tokens)
	fmt.Fprintf(stdout, "generated_ids: %v\n", generated)
	fmt.Fprintf(stdout, "decoded: %q\n", vocab.Decode(generated))
	return 0
}

// runQwen4Host runs a Qwen4 model on the host forward path. The Vulkan
// implementation for Qwen4's HC/MoE/PLE graph is added separately; until then
// this keeps the real-model smoke test and correctness work CPU-only.
func runQwen4Host(cfg *Config, path string, tokens []int32, gen int, speculative bool, draftMax int, stdout, stderr io.Writer) int {
	set, err := gguf.OpenSetPath(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer set.Close()
	mc, err := modelcfg.FromGGUF(set)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	vocab, err := tokenizer.FromGGUF(set.Files[0])
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "loading Qwen4 weights from %d shard(s) (%d tensors)...\n", len(set.Files), len(set.Tensors))
	t0 := time.Now()
	w, err := qwen4.LoadFromGGUF(set, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stderr, "weights loaded in %s\n", time.Since(t0).Round(time.Millisecond))
	m := qwen4.NewModel(w)
	be, err := resolveBackend(uint64(set.Size())+gpuHeadroomBytes, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if be != nil {
		defer func() { m.FreeDevice(); be.Close() }()
		m.Backend = be
	}
	t1 := time.Now()
	var specStats qwen4.SpecStats
	generated, err := m.Generate(tokens, qwen4.GenerateOptions{
		MaxTokens:   gen,
		Speculative: speculative,
		DraftMax:    draftMax,
		IsEOS:       vocab.IsEOS,
		SpecStats:   &specStats,
	})
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if cfg.LogLevel != "quiet" {
		fmt.Fprintf(stderr, "generated %d tokens in %s\n", len(generated), time.Since(t1).Round(time.Millisecond))
		if speculative {
			fmt.Fprintf(stderr, "speculative: rounds=%d drafted=%d accepted=%d acceptance=%.3f\n",
				specStats.Rounds, specStats.Drafted, specStats.Accepted, specStats.Rate())
		}
	}
	fmt.Fprintf(stdout, "prompt_tokens: %v\n", tokens)
	fmt.Fprintf(stdout, "generated_ids: %v\n", generated)
	fmt.Fprintf(stdout, "decoded: %q\n", vocab.Decode(generated))
	return 0
}

func parseTokens(s string) ([]int32, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	out := make([]int32, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil {
			return nil, fmt.Errorf("invalid token %q", p)
		}
		out = append(out, int32(v))
	}
	return out, nil
}

func lastNextN(t *compute.Tensor, n, hc int) []float32 {
	if t == nil {
		return nil
	}
	T := t.Ne(2)
	out := make([]float32, n*hc)
	copy(out, t.F32[(T-1)*n*hc:T*n*hc])
	return out
}

func hiddenHC(v []float32, n, hc int) *compute.Tensor {
	return &compute.Tensor{Dims: []int{n, hc, 1}, F32: v}
}

func columnNextN(t *compute.Tensor, n, hc, col int) []float32 {
	out := make([]float32, n*hc)
	copy(out, t.F32[col*n*hc:(col+1)*n*hc])
	return out
}

func argmaxColumn(t *compute.Tensor, col, vocab int) int32 {
	row := t.F32[col*vocab : (col+1)*vocab]
	var best int32
	var bestV float32
	for i, v := range row {
		if i == 0 || v > bestV {
			best, bestV = int32(i), v
		}
	}
	return best
}

func lastColumn(t *compute.Tensor, vocab, col int) *compute.Tensor {
	return &compute.Tensor{Dims: []int{vocab, 1}, Type: t.Type, F32: t.F32[col*vocab : (col+1)*vocab]}
}

func argmax(logits *compute.Tensor) int32 {
	best := 0
	n := logits.Ne(0)
	for i := 1; i < n; i++ {
		if logits.F32[i] > logits.F32[best] {
			best = i
		}
	}
	return int32(best)
}

func cmdEvaluate(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("evaluate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	promptsFile := fs.String("prompts", "", "file with one refusal prompt per line")
	baseFile := fs.String("base", "", "optional base GGUF to compute KL divergence against")
	system := fs.String("system", "You are a helpful assistant.", "system prompt")
	maxTokens := fs.Int("max-tokens", 32, "tokens to generate per prompt for refusal detection")
	kw := fs.String("keywords", "", "comma-separated refusal keywords (default built-in)")
	pplFile := fs.String("perplexity", "", "text file to score for corpus perplexity")
	window := fs.Int("window", evaluate.DefaultPPLWindow, "tokens per perplexity forward pass (0 = whole file)")
	tasksFile := fs.String("tasks", "", "JSONL multiple-choice tasks to score for accuracy")
	tasksNormalize := fs.Bool("tasks-normalize", true, "length-normalize each choice score")
	tasksVerbose := fs.Bool("tasks-verbose", false, "print per-item task scores")
	speculative := fs.Bool("speculative", false, "use Qwen4 MTP speculative decoding for refusal evaluation")
	draftMax := fs.Int("draft-max", 4, "maximum MTP draft tokens per round")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if *promptsFile == "" && *pplFile == "" && *tasksFile == "" {
		fmt.Fprintln(stderr, "error: one of --prompts, --perplexity, or --tasks is required")
		return 2
	}

	// Qwen4 has its own evaluator; detect it before building the Qwen3.8 model.
	prePath, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	preSet, err := gguf.OpenSetPath(prePath)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	preMC, err := modelcfg.FromGGUF(preSet)
	preSet.Close()
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if preMC.Arch == "qwen4exp" {
		return cmdEvaluateQwen4(cfg, prePath, *promptsFile, *baseFile, *system, *maxTokens, *kw, *pplFile, *tasksFile, *speculative, *draftMax, stdout, stderr)
	}

	newModel := func(path string, be compute.Backend) (*qwen38.Model, *tokenizer.Vocab, func(), error) {
		g, err := gguf.Open(path)
		if err != nil {
			return nil, nil, nil, err
		}
		mc, err := modelcfg.FromGGUF(g)
		if err != nil {
			g.Close()
			return nil, nil, nil, err
		}
		vocab, err := tokenizer.FromGGUF(g)
		if err != nil {
			g.Close()
			return nil, nil, nil, err
		}
		w, err := qwen38.LoadFromGGUF(g, mc)
		if err != nil {
			g.Close()
			return nil, nil, nil, err
		}
		m := qwen38.NewModel(w)
		m.Backend = be
		cleanup := func() {
			m.FreeDevice()
			g.Close()
		}
		return m, vocab, cleanup, nil
	}

	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	need := gpuHeadroomBytes + fileModelBytes(path)
	if *baseFile != "" {
		need += fileModelBytes(*baseFile)
	}
	be, err := resolveBackend(need, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer func() {
		if be != nil {
			be.Close()
		}
	}()
	m, vocab, cleanup, err := newModel(path, be)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer cleanup()

	if *pplFile != "" {
		data, err := os.ReadFile(*pplFile)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		tokens := vocab.Encode(string(data))
		res, err := evaluate.PerplexityWindowed(m, tokens, *window)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "perplexity: %.4f (nll %.4f, %d tokens, window %d)\n",
			res.Perplexity, res.NLL, res.Tokens, *window)
	}

	if *tasksFile != "" {
		items, err := evaluate.LoadTasks(*tasksFile)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		results, acc, err := evaluate.MultipleChoice(m, vocab, items, *tasksNormalize)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		if *tasksVerbose {
			for _, r := range results {
				fmt.Fprintf(stdout, "  %-20s predicted=%d correct=%t scores=%v\n",
					r.ID, r.Predicted, r.Correct, r.Scores)
			}
		}
		fmt.Fprintf(stdout, "accuracy: %.4f (%d items, normalise=%t)\n", acc, len(items), *tasksNormalize)
	}

	if *promptsFile != "" {
		lines := readLines(*promptsFile, 0)
		if len(lines) == 0 {
			fmt.Fprintln(stderr, "error: no prompts loaded")
			return 2
		}
		keywords := evaluate.DefaultKeywords
		if *kw != "" {
			keywords = strings.Split(*kw, ",")
		}
		prompts := encodePrompts(vocab, *system, lines)
		rate, err := evaluate.RefusalRate(m, vocab, prompts, *maxTokens, keywords)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "refusal_rate: %.4f (%d prompts, up to %d tokens)\n", rate, len(prompts), *maxTokens)

		if *baseFile != "" {
			base, _, baseCleanup, err := newModel(*baseFile, be)
			if err != nil {
				fmt.Fprintln(stderr, "error:", err)
				return 1
			}
			defer baseCleanup()
			kl, err := evaluate.KLDivergence(base, m, prompts)
			if err != nil {
				fmt.Fprintln(stderr, "error:", err)
				return 1
			}
			fmt.Fprintf(stdout, "kl_divergence: %.5f\n", kl)
		}
	}
	return 0
}

// cmdDataset tokenizes extractor JSONL with the model chat template and reports
// assistant-only loss-mask statistics.
func cmdEvaluateQwen4(cfg *Config, path, promptsFile, baseFile, system string, maxTokens int, kw, pplFile, tasksFile string, speculative bool, draftMax int, stdout, stderr io.Writer) int {
	if pplFile != "" || tasksFile != "" {
		fmt.Fprintln(stderr, "error: --perplexity/--tasks are not implemented for Qwen4 yet; use --prompts")
		return 2
	}
	if promptsFile == "" {
		fmt.Fprintln(stderr, "error: --prompts is required for Qwen4 evaluation")
		return 2
	}
	type loaded struct {
		m     *qwen4.Model
		vocab *tokenizer.Vocab
		set   *gguf.Set
		be    compute.Backend
	}
	load := func(p string) (*loaded, error) {
		set, err := gguf.OpenSetPath(p)
		if err != nil {
			return nil, err
		}
		mc, err := modelcfg.FromGGUF(set)
		if err != nil {
			set.Close()
			return nil, err
		}
		vocab, err := tokenizer.FromGGUF(set.Files[0])
		if err != nil {
			set.Close()
			return nil, err
		}
		w, err := qwen4.LoadFromGGUF(set, mc)
		if err != nil {
			set.Close()
			return nil, err
		}
		m := qwen4.NewModel(w)
		be, err := resolveBackend(uint64(set.Size())+gpuHeadroomBytes, cfg, stderr)
		if err != nil {
			set.Close()
			return nil, err
		}
		if be != nil {
			m.Backend = be
		}
		return &loaded{m: m, vocab: vocab, set: set, be: be}, nil
	}
	lines := readLines(promptsFile, 0)
	if len(lines) == 0 {
		fmt.Fprintln(stderr, "error: no prompts loaded")
		return 2
	}
	keywords := evaluate.DefaultKeywords
	if kw != "" {
		keywords = strings.Split(kw, ",")
	}

	cur, err := load(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer func() {
		cur.m.FreeDevice()
		if cur.be != nil {
			cur.be.Close()
		}
		cur.set.Close()
	}()
	prompts := encodePrompts(cur.vocab, system, lines)
	var rate float64
	if speculative {
		rate, err = evaluate.RefusalRateQwen4Speculative(cur.m, cur.vocab, prompts, maxTokens, keywords, draftMax)
	} else {
		rate, err = evaluate.RefusalRateQwen4(cur.m, cur.vocab, prompts, maxTokens, keywords)
	}
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stdout, "refusal_rate: %.4f (%d prompts, up to %d tokens)\n", rate, len(prompts), maxTokens)

	if baseFile != "" {
		baseline, err := load(baseFile)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		baseLogits, err := evaluate.BaselineLogitsQwen4(baseline.m, prompts)
		baseline.m.FreeDevice()
		if baseline.be != nil {
			baseline.be.Close()
		}
		baseline.set.Close()
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		kl, err := evaluate.KLFromBaselineQwen4(baseLogits, cur.m, prompts)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "kl_divergence: %.5f\n", kl)
	}
	return 0
}

func cmdDataset(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("dataset", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	var datasets stringList
	fs.Var(&datasets, "dataset", "extractor output directory (repeatable)")
	seqLen := fs.Int("seq-len", 0, "truncate sequences to N tokens (0 = no limit)")
	minTarget := fs.Int("min-target", 1, "drop examples with fewer trainable tokens")
	valRatio := fs.Float64("val-ratio", 0.02, "validation split ratio")
	subagents := fs.Bool("include-subagents", false, "include the subagents/ tree")
	effort := fs.String("reasoning-effort", "xhigh", "xhigh|medium|low")
	noThink := fs.Bool("no-thinking", false, "render with enable_thinking=false")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if len(datasets) == 0 {
		fmt.Fprintln(stderr, "error: --dataset is required")
		return 2
	}
	if *valRatio < 0 || *valRatio >= 1 {
		fmt.Fprintln(stderr, "error: --val-ratio must be in [0, 1)")
		return 2
	}

	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	g, err := gguf.Open(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer g.Close()
	vocab, err := tokenizer.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	d, err := dataset.OpenAll(datasets, dataset.WithSubagents(*subagents))
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	recs, err := d.Sessions()
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	opt := dataset.DefaultBuildOptions()
	if mc.Arch == "qwen4exp" {
		opt.Render.Template = "qwen4"
	}
	opt.MaxSeqLen = *seqLen
	opt.MinTargetTokens = *minTarget
	opt.Render.ReasoningEffort = *effort
	opt.Render.EnableThinking = !*noThink
	opt.Render.Tools = d.Manifest.Tools
	exs, err := dataset.BuildExamples(vocab, recs, opt)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	train, val := dataset.Split(exs, *valRatio)

	fmt.Fprintf(stdout, "datasets:       %s\n", strings.Join(d.Roots(), ", "))
	fmt.Fprintf(stdout, "manifest:       version=%s strict=%v\n", d.Manifest.Version, d.Manifest.Strict)
	fmt.Fprintf(stdout, "tokenizer:      pre=%s tools=%d\n", vocab.Pre, len(d.Manifest.Tools))
	fmt.Fprintf(stdout, "sessions:       %d\n", len(recs))
	fmt.Fprintf(stdout, "examples:       %d (dropped %d)\n", len(exs), len(recs)-len(exs))
	fmt.Fprintf(stdout, "tokens:         %d total, avg %.1f\n", dataset.TotalTokens(exs), avg(dataset.TotalTokens(exs), len(exs)))
	fmt.Fprintf(stdout, "target tokens:  %d total, avg %.1f\n", dataset.TotalLossTokens(exs), avg(dataset.TotalLossTokens(exs), len(exs)))
	fmt.Fprintf(stdout, "mask ratio:     %.4f\n", ratio(dataset.TotalLossTokens(exs), dataset.TotalTokens(exs)))
	fmt.Fprintf(stdout, "split:          train=%d val=%d\n", len(train), len(val))
	return 0
}

// cmdStatus prints the progress of a running (or last finished) long job,
// reading the status file written by train/abliterate/search.
func cmdStatus(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	fs.SetOutput(stderr)
	file := fs.String("file", "", "status file (overrides --status-file)")
	fs.StringVar(&cfg.StatusFile, "status-file", cfg.StatusFile, "progress status file")
	asJSON := fs.Bool("json", false, "print the raw status JSON")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	path := *file
	if path == "" {
		path = status.Path(cfg.StatusFile)
	}
	st, err := status.Read(path)
	if err != nil {
		if os.IsNotExist(err) {
			fmt.Fprintf(stdout, "no status file at %s\n", path)
			return 0
		}
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if *asJSON {
		data, err := json.MarshalIndent(st, "", "  ")
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintln(stdout, string(data))
		return 0
	}
	status.Render(stdout, st)
	return 0
}

func cmdTrainQwen4(cfg *Config, path string, mc *modelcfg.Config, vocab *tokenizer.Vocab, datasets []string, steps, seqLen int, lr float64, rank int, alpha float64, accum, warmup int, maxGrad float64, seed int64, out, adapterOut string, valRatio float64, subagents bool, limit int, resume string, saveEvery int, evalCkpt string, deviceTrain bool, stdout, stderr io.Writer) int {
	set, err := gguf.OpenSetPath(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer set.Close()
	fmt.Fprintf(stderr, "loading Qwen4 weights from %d shard(s)...\n", len(set.Files))
	w, err := qwen4.LoadFromGGUF(set, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	cfgq, err := qwen4.FromModelcfg(mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	lo := train.Qwen4LoRA()
	lo.Rank = rank
	lo.Alpha = float32(alpha)
	if evalCkpt != "" {
		return runQwen4EvalCheckpoint(set, w, cfgq, lo, evalCkpt, out, stdout, stderr)
	}

	d, err := dataset.OpenAll(datasets, dataset.WithSubagents(subagents))
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	recs, err := d.Sessions()
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if limit > 0 && len(recs) > limit {
		recs = recs[:limit]
	}
	bo := dataset.DefaultBuildOptions()
	bo.Render.Template = "qwen4"
	bo.MaxSeqLen = seqLen
	bo.Render.Tools = d.Manifest.Tools
	exs, err := dataset.BuildExamples(vocab, recs, bo)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if len(exs) == 0 {
		fmt.Fprintln(stderr, "error: no training examples built")
		return 1
	}
	toTrain := func(src []dataset.Example) []train.Example {
		out := make([]train.Example, len(src))
		for i, e := range src {
			mask := make([]bool, len(e.Mask))
			for j, m := range e.Mask {
				mask[j] = m != 0
			}
			out[i] = train.Example{Tokens: e.IDs, LossMask: mask}
		}
		return out
	}
	trainSet, valSet := dataset.Split(exs, valRatio)
	data := toTrain(trainSet)
	valData := toTrain(valSet)

	if cfg.Backend != "cpu" && deviceTrain && evalCkpt == "" {
		be, berr := resolveBackend(uint64(set.Size())+(8<<30), cfg, stderr)
		if berr != nil {
			fmt.Fprintln(stderr, "error:", berr)
			return 1
		}
		if be != nil {
			defer be.Close()
			opts := deviceTrainOpts{
				steps: steps, accum: accum, warmup: warmup, maxGrad: maxGrad, lr: lr,
				seed: seed, checkpoint: true, adapterOut: adapterOut, out: out,
				resume: resume, saveEvery: saveEvery,
			}
			devT := seqLen
			maxLen := 0
			for _, ex := range append(append([]train.Example(nil), data...), valData...) {
				if len(ex.Tokens) > maxLen {
					maxLen = len(ex.Tokens)
				}
			}
			if maxLen > 0 && maxLen < devT && os.Getenv("QWEN4_ALLOC_ONLY") != "1" {
				devT = maxLen
			}
			if devT < 2 {
				devT = 2
			}
			devData := padQwen4Examples(data, devT)
			devVal := padQwen4Examples(valData, devT)
			return runQwen4DeviceTrain(cfg, set, w, cfgq, lo, devData, devVal, stdout, stderr, opts, be)
		}
	}

	if resume != "" || saveEvery > 0 {
		fmt.Fprintln(stderr, "error: Qwen4 device checkpoints require a Vulkan backend; remove --resume/--save-every or use --backend auto/vulkan")
		return 2
	}
	fmt.Fprintln(stderr, "warning: the Qwen4 host trainer builds an autograd graph per token; use small --seq-len/--limit for now")
	tm := train.NewQwen4Model(cfgq, w, lo, uint64(seed))
	be, err := resolveBackend(uint64(set.Size())+gpuHeadroomBytes, cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if be != nil {
		defer func() { tm.FreeDevice(); be.Close() }()
		tm.Backend = be
		fmt.Fprintln(stderr, "Qwen4 base matmuls are offloaded to Vulkan; the autograd graph and adapters stay on the host")
	}

	fmt.Fprintf(stderr, "training: %d examples (%d val), %d adapters, %d trainable tensors\n",
		len(data), len(valSet), len(tm.Adapters()), len(tm.Params()))
	if len(valSet) > 0 {
		fmt.Fprintf(stderr, "val loss before: %.4f\n", meanLoss(tm, valData))
	}
	params := tm.Params()
	o := train.NewAdamW(train.DefaultAdamW(float32(lr)), params)
	sched := train.CosineSchedule(float32(lr), float32(lr)*0.1, warmup, steps)
	tr := &train.Trainer{Cfg: train.TrainerConfig{Steps: steps, Accum: accum, MaxGradNorm: float32(maxGrad), LogEvery: 1, Seed: uint64(seed)}}
	hist, err := tr.Run(tm, o, sched, data, func(step int, loss float32) {
		if cfg.LogLevel != "quiet" {
			fmt.Fprintf(stderr, "step %d/%d: loss %.4f lr %.2e\n", step+1, steps, loss, sched(step))
		}
	})
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if len(hist) > 0 {
		fmt.Fprintf(stderr, "final loss: %.4f\n", hist[len(hist)-1])
	}
	if adapterOut != "" {
		if err := train.SaveCheckpoint(adapterOut, params); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stderr, "wrote adapters: %s\n", adapterOut)
	}
	if out != "" {
		fmt.Fprintf(stderr, "merging adapters into %s...\n", out)
		if err := tm.WriteMerged(set, out); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "wrote %s\n", out)
	}
	return 0
}

func runQwen4EvalCheckpoint(set *gguf.Set, w *qwen4.Weights, cfg *qwen4.Config, lo train.LoRAConfig, ckptPath, out string, stdout, stderr io.Writer) int {
	tm := train.NewQwen4Model(cfg, w, lo, 0)
	params := tm.Params()
	step := 0
	if ck, err := train.LoadDeviceCheckpoint(ckptPath); err == nil {
		if len(ck.Params) != len(params) {
			fmt.Fprintf(stderr, "error: checkpoint has %d adapter tensors, model expects %d (LoRA rank/targets must match the run)\n", len(ck.Params), len(params))
			return 1
		}
		for i := range params {
			if len(ck.Params[i].F32) != len(params[i].F32) {
				fmt.Fprintf(stderr, "error: adapter tensor %d size mismatch\n", i)
				return 1
			}
			copy(params[i].F32, ck.Params[i].F32)
		}
		step = ck.Step
	} else if err := train.LoadCheckpoint(ckptPath, params); err != nil {
		fmt.Fprintf(stderr, "error: %v (device checkpoint: %v)\n", err, err)
		return 1
	}
	fmt.Fprintf(stderr, "checkpoint %s: step %d, %d adapter tensors\n", ckptPath, step, len(params))
	if out == "" {
		fmt.Fprintln(stderr, "no --out given; nothing written (pass --out <file.gguf> to merge for evaluation)")
		return 0
	}
	t0 := time.Now()
	if err := tm.WriteMerged(set, out); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stdout, "wrote merged model: %s (%s)\n", out, time.Since(t0).Round(time.Second))
	return 0
}

// padQwen4Examples pads every example to the fixed device sequence length so
// the resident blocks keep their preallocated shapes. Padded positions are
// masked out of the loss and are causally after every real token.
func padQwen4Examples(src []train.Example, T int) []train.Example {
	out := make([]train.Example, len(src))
	for i, e := range src {
		tokens := make([]int32, T)
		mask := make([]bool, T)
		n := len(e.Tokens)
		if n > T {
			n = T
		}
		copy(tokens, e.Tokens[:n])
		for j := 0; j < n; j++ {
			if j < len(e.LossMask) {
				mask[j] = e.LossMask[j]
			}
		}
		out[i] = train.Example{Tokens: tokens, LossMask: mask}
	}
	return out
}

func runQwen4DeviceTrain(cfg *Config, set *gguf.Set, w *qwen4.Weights, qcfg *qwen4.Config, loCfg train.LoRAConfig, data, valData []train.Example, stdout, stderr io.Writer, o deviceTrainOpts, be compute.Backend) int {
	T := 0
	if len(data) > 0 {
		T = len(data[0].Tokens)
	}
	for _, ex := range data {
		if len(ex.Tokens) != T {
			fmt.Fprintln(stderr, "error: internal Qwen4 padding mismatch")
			return 1
		}
	}
	if T < 2 {
		fmt.Fprintln(stderr, "error: Qwen4 device path requires examples with at least 2 tokens")
		return 1
	}
	graphT := T
	stream := false
	if v := os.Getenv("QWEN4_CHUNK"); v != "" {
		n, perr := strconv.Atoi(v)
		if perr != nil || n < 0 {
			fmt.Fprintf(stderr, "error: invalid QWEN4_CHUNK %q\n", v)
			return 1
		}
		if n > 0 && n < T {
			if n < 2 {
				fmt.Fprintln(stderr, "error: QWEN4_CHUNK must be at least 2")
				return 1
			}
			graphT = n
		}
	}
	fmt.Fprintf(stderr, "building resident Qwen4 device graph (%d layers, seq len %d)...\n", qcfg.NLayer, graphT)
	dm, err := train.NewDeviceQwen4Model(be, qcfg, w, graphT, loCfg, uint64(o.seed))
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer dm.Free()
	poolCap := uint64(12 << 30)
	if graphT != T {
		poolCap = 1 << 30
	}
	if v := os.Getenv("QWEN4_POOL_GB"); v != "" {
		if n, perr := strconv.ParseUint(v, 10, 64); perr == nil {
			poolCap = n << 30
		}
	}
	if graphT != T {
		fullAttn := 0
		for il := 0; il < qcfg.NLayer; il++ {
			if !qcfg.IsRecurrent(il) {
				fullAttn++
			}
		}
		kvBytes := uint64(fullAttn) * 2 * uint64(qcfg.HeadDim) * uint64(qcfg.NHeadKV) * uint64(T) * 4
		hostKV := os.Getenv("QWEN4_KV_HOST") == "1"
		kvQ8 := os.Getenv("QWEN4_KV_Q8") == "1"
		if kvQ8 && qcfg.HeadDim%64 != 0 {
			fmt.Fprintf(stderr, "error: Q8 K/V needs headDim %% 64, got %d\n", qcfg.HeadDim)
			return 1
		}
		dm.SetHostKV(hostKV)
		kvQuant := "f32"
		if kvQ8 {
			dm.SetKVQuant(quant.TypeQ8_0)
			kvQuant = "q8_0"
		}
		if hostKV && !kvQ8 {
			// Host F32 K/V currently feeds dense chunk attention only; QSA
			// still materialises per-query selected K/V.
			dm.SetQSA(false)
			fmt.Fprintln(stderr, "note: host F32 KV mode disables QSA and uses dense chunk attention")
		}
		if err := dm.SetChunkSize(graphT); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stderr, "KV cache: host=%v type=%s, estimated F32 prefix %s at %d tokens\n", hostKV, kvQuant, humanBytes(int64(kvBytes)), T)
		stream = os.Getenv("QWEN4_CHUNK_STREAM") == "1"
		fmt.Fprintf(stderr, "chunked training enabled: %d-token chunks over %d-token examples\n", graphT, T)
		if stream {
			fmt.Fprintf(stderr, "chunk stream mode: %d chunk(s) per optimizer step, resumable at chunk boundaries\n", o.accum)
		}
		if o.checkpoint {
			fmt.Fprintln(stderr, "chunked activation checkpointing enabled")
		}
		if !qwen4.QSADeviceEnabled() {
			dm.SetQSA(false)
			fmt.Fprintln(stderr, "note: QWEN4_QSA_DEVICE is not set; chunked training uses dense attention")
		}
		// Allocate persistent chunk state before the scratch arena is enabled.
		if err := dm.PrepareChunked(T); err != nil {
			fmt.Fprintln(stderr, "error: prepare chunk state:", err)
			return 1
		}
		if cfg.LogLevel != "quiet" {
			logDeviceStats(stderr, "chunk state resident", be)
		}
		logQwen4KVEstimate(stderr, qcfg, T)
		if os.Getenv("QWEN4_ALLOC_ONLY") == "1" {
			fmt.Fprintln(stderr, "allocation-only run: chunk state and caches are resident; exiting before training")
			return 0
		}
	}
	if o.out == "" {
		// Adapter-only runs do not need the host weight bytes; releasing them
		// keeps the final adapter sync well below the host memory limit.
		w.FreeRawExceptEmbeddings()
		runtime.GC()
		debug.FreeOSMemory()
	}
	dm.SetCheckpoint(o.checkpoint)
	trimBackendPool(be, poolCap)
	if cfg.LogLevel != "quiet" {
		logMemory(stderr, "device model resident")
		logDeviceStats(stderr, "device model resident", be)
	}
	fmt.Fprintln(stderr, "allocating device optimizer state...")
	opt, err := train.NewDeviceAdamW(be, train.DefaultAdamW(float32(o.lr)), dm.AdapterLins())
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	trimBackendPool(be, poolCap)
	if cfg.LogLevel != "quiet" {
		logDeviceStats(stderr, "optimizer resident", be)
	}
	if o.checkpoint {
		if sc, ok := be.(interface{ EnableScratch(uint64) error }); ok {
			scratch := uint64(3<<30) + uint64(graphT)*(16<<20)
			if scratch < 4<<30 {
				scratch = 4 << 30
			}
			if scratch > 12<<30 {
				scratch = 12 << 30
			}
			// Chunked training keeps activations chunk-sized; leave VRAM for
			// the KV caches and selection buffers on 48 GiB cards.
			if graphT != T {
				scratch = 2 << 30
			}
			if v := os.Getenv("QWEN4_SCRATCH_GB"); v != "" {
				if n, perr := strconv.ParseUint(v, 10, 64); perr == nil {
					scratch = n << 30
				}
			}
			if scratch == 0 {
				// Explicitly disabled.
			} else if err := sc.EnableScratch(scratch); err != nil {
				fmt.Fprintf(stderr, "warning: device scratch arena unavailable: %v\n", err)
			} else if cfg.LogLevel != "quiet" {
				fmt.Fprintf(stderr, "device scratch arena: %s (seq len %d)\n", humanBytes(int64(scratch)), graphT)
				logDeviceStats(stderr, "scratch configured", be)
			}
		}
	}

	startStep := 0
	if o.resume != "" {
		if _, statErr := os.Stat(o.resume); statErr == nil {
			startStep, err = dm.LoadDeviceState(o.resume, opt)
			if err != nil {
				fmt.Fprintln(stderr, "error: resume:", err)
				return 1
			}
			fmt.Fprintf(stderr, "resumed from %s at step %d\n", o.resume, startStep)
		} else if o.saveEvery <= 0 {
			fmt.Fprintf(stderr, "note: %s does not exist; starting a fresh run\n", o.resume)
		}
	} else if o.saveEvery > 0 {
		fmt.Fprintln(stderr, "error: --save-every requires --resume <checkpoint-path>")
		return 1
	}
	if startStep >= o.steps {
		fmt.Fprintf(stderr, "error: checkpoint step %d >= --steps %d; nothing to do\n", startStep, o.steps)
		return 1
	}

	fmt.Fprintf(stderr, "Qwen4 device training: %d examples (%d val), %d adapters, seq len %d, steps %d..%d\n",
		len(data), len(valData), len(dm.AdapterLins()), T, startStep, o.steps)
	if len(valData) > 0 {
		if vl, err := dm.EvalLoss(valData); err == nil {
			fmt.Fprintf(stderr, "val loss before: %.4f\n", vl)
		}
	}

	resumeExample, resumeOffset := -1, 0
	if stream && o.resume != "" {
		chunkPath := o.resume + ".chunk"
		if _, statErr := os.Stat(chunkPath); statErr == nil {
			meta, err := dm.LoadChunkCheckpointFor(chunkPath, T)
			if err != nil {
				fmt.Fprintln(stderr, "error: chunk resume:", err)
				return 1
			}
			if meta.Step != startStep {
				fmt.Fprintf(stderr, "note: ignoring chunk checkpoint at step %d (device checkpoint is step %d)\n", meta.Step, startStep)
			} else if meta.Example < 0 || meta.Example >= len(data) {
				fmt.Fprintf(stderr, "note: ignoring chunk checkpoint with example %d\n", meta.Example)
			} else {
				resumeExample, resumeOffset = meta.Example, meta.Offset
				fmt.Fprintf(stderr, "resuming chunk state at example %d, offset %d\n", resumeExample, resumeOffset)
			}
		}
	}

	tr := &train.DeviceQwen4Trainer{
		Model: dm, Opt: opt,
		Cfg: train.DeviceTrainerConfig{
			Steps: o.steps, StartStep: startStep, Accum: o.accum, MaxGradNorm: float32(o.maxGrad),
			ChunkStream: stream, ResumeExample: resumeExample, ResumeOffset: resumeOffset,
		},
	}
	sched := train.CosineSchedule(float32(o.lr), float32(o.lr)*0.1, o.warmup, o.steps)

	runStart := time.Now()
	last := runStart
	var stepTimes []time.Duration

	stPath := status.Path(cfg.StatusFile)
	st := status.New("train", cfg.Model, o.steps, "step")
	st.Phase = "training"
	st.Done = startStep
	st.CheckpointPath = o.resume
	st.CheckpointEvery = o.saveEvery
	if o.saveEvery > 0 {
		st.CheckpointTotal = (o.steps + o.saveEvery - 1) / o.saveEvery
		st.CheckpointDone = startStep / o.saveEvery
	} else {
		st.CheckpointTotal = 1
	}
	st.Message = fmt.Sprintf("training steps %d..%d", startStep, o.steps)
	sw := status.NewWriter(stPath, st)
	if sw.Err() != nil {
		fmt.Fprintf(stderr, "warning: cannot write status file %s: %v\n", stPath, sw.Err())
	}
	var bestLoss float32

	onStep := func(step int, loss float32) {
		now := time.Now()
		dt := now.Sub(last)
		last = now
		stepTimes = append(stepTimes, dt)
		if o.saveEvery > 0 && (step+1)%o.saveEvery == 0 && o.resume != "" {
			if err := dm.SaveDeviceState(o.resume, opt); err != nil {
				fmt.Fprintf(stderr, "warning: checkpoint save failed: %v\n", err)
			} else {
				if stream {
					meta := train.ChunkTrainMeta{Step: step + 1, Example: tr.ChunkExample(), Offset: tr.ChunkOffset()}
					if err := dm.SaveChunkCheckpoint(o.resume+".chunk", meta); err != nil {
						fmt.Fprintf(stderr, "warning: chunk checkpoint save failed: %v\n", err)
					}
				}
				st.CheckpointDone++
				if cfg.LogLevel != "quiet" {
					fmt.Fprintf(stderr, "checkpoint saved at step %d\n", step+1)
					logMemory(stderr, fmt.Sprintf("checkpoint step %d", step+1))
				}
			}
		}
		done := step + 1 - startStep
		elapsed := now.Sub(runStart)
		var remaining time.Duration
		if done > 0 {
			remaining = time.Duration(float64(o.steps-(step+1)) * elapsed.Seconds() / float64(done) * float64(time.Second))
		}
		if bestLoss == 0 || loss < bestLoss {
			bestLoss = loss
		}
		st.Done = step + 1
		st.Loss = float64(loss)
		st.BestLoss = float64(bestLoss)
		st.LR = float64(sched(step))
		st.ETASeconds = remaining.Seconds()
		st.Message = fmt.Sprintf("step %d/%d  loss %.4f  lr %.2e", step+1, o.steps, loss, sched(step))
		sw.Save()

		if cfg.LogLevel == "quiet" {
			return
		}
		fmt.Fprintf(stderr, "step %d/%d: loss %.4f lr %.2e  %s/step  elapsed %s  eta %s\n",
			step+1, o.steps, loss, sched(step),
			dt.Round(time.Millisecond), elapsed.Round(time.Second), remaining.Round(time.Second))
		logDeviceStats(stderr, fmt.Sprintf("step %d", step+1), be)
	}
	hist, err := tr.Run(data, sched, onStep)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		sw.Finish("failed")
		return 1
	}
	st.CheckpointDone = st.CheckpointTotal
	st.Phase = "merging"
	st.Message = "training complete; writing outputs"
	sw.Save()
	if vb, ok := be.(*vulkan.Backend); ok {
		if st := vb.Stats(); st.PeakDeviceBytes > 0 {
			fmt.Fprintf(stderr, "peak device memory: %s\n", humanBytes(int64(st.PeakDeviceBytes)))
		}
	}
	if len(hist) == 0 {
		fmt.Fprintln(stderr, "error: no steps run")
		return 1
	}
	fmt.Fprintf(stdout, "steps: %d\n", len(hist))
	fmt.Fprintf(stdout, "initial_loss: %.4f\n", hist[0])
	fmt.Fprintf(stdout, "final_loss: %.4f\n", hist[len(hist)-1])
	fmt.Fprintf(stdout, "wall_time: %s\n", time.Since(runStart).Round(time.Second))
	if len(valData) > 0 {
		if vl, err := dm.EvalLoss(valData); err == nil {
			fmt.Fprintf(stdout, "val_loss: %.4f\n", vl)
		}
	}
	if o.resume != "" {
		runtime.GC()
		debug.FreeOSMemory()
		if err := dm.SaveDeviceState(o.resume, opt); err != nil {
			fmt.Fprintln(stderr, "error: final checkpoint save:", err)
			return 1
		}
		fmt.Fprintf(stdout, "checkpoint: %s\n", o.resume)
		logMemory(stderr, "after final checkpoint")
	}
	if o.adapterOut != "" {
		fmt.Fprintln(stderr, "syncing adapters to host...")
		logMemory(stderr, "before adapter sync")
		if err := dm.SyncAdapters(); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		logMemory(stderr, "after adapter sync")
		if err := train.SaveCheckpoint(o.adapterOut, dm.Params()); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "wrote adapters: %s\n", o.adapterOut)
	}
	if o.out != "" {
		fmt.Fprintf(stderr, "merging %d adapters into %s...\n", len(dm.AdapterLins()), o.out)
		runtime.GC()
		debug.FreeOSMemory()
		logMemory(stderr, "before merge")
		t0 := time.Now()
		if err := dm.WriteMerged(set, o.out); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		logMemory(stderr, "after merge")
		fmt.Fprintf(stdout, "wrote merged model: %s (%s)\n", o.out, time.Since(t0).Round(time.Second))
	}
	sw.Finish("done")
	return 0
}

// cmdTrain runs QLoRA fine-tuning on the extractor dataset. The quantized base
// is frozen and only F32 LoRA adapters are trained. It uses the device-resident
// Vulkan graph by default and falls back to the host autograd reference when no
// suitable Vulkan device is available (--backend auto).
func cmdTrain(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	var datasets stringList
	fs.Var(&datasets, "dataset", "extractor output directory (repeatable)")
	steps := fs.Int("steps", 50, "optimizer steps")
	seqLen := fs.Int("seq-len", 512, "max sequence length (front truncation)")
	lr := fs.Float64("lr", 1e-4, "peak learning rate")
	rank := fs.Int("rank", 16, "LoRA rank")
	alpha := fs.Float64("alpha", 32, "LoRA alpha")
	accum := fs.Int("accum", 1, "gradient accumulation steps")
	warmup := fs.Int("warmup", 10, "warmup steps")
	maxGrad := fs.Float64("max-grad-norm", 1.0, "gradient clipping norm (0 = off)")
	seed := fs.Int64("seed", 1, "seed")
	out := fs.String("out", "", "output merged GGUF path")
	adapterOut := fs.String("adapter-out", "", "LoRA adapter checkpoint path")
	valRatio := fs.Float64("val-ratio", 0.0, "validation split ratio (0 = train on all)")
	subagents := fs.Bool("include-subagents", false, "include the subagents/ tree")
	limit := fs.Int("limit", 0, "use only the first N sessions (0 = all)")
	checkpoint := fs.Bool("checkpoint", true, "activation checkpointing (device path)")
	resume := fs.String("resume", "", "device checkpoint file to resume from (and save to)")
	saveEvery := fs.Int("save-every", 0, "write the device checkpoint every N steps (0 = only at the end)")
	evalCkpt := fs.String("eval-checkpoint", "", "load a device checkpoint, merge its adapters into --out on the CPU, and exit")
	deviceTrain := fs.Bool("device", true, "use the fully device-resident trainer when a Vulkan backend is available")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if len(datasets) == 0 && *evalCkpt == "" {
		fmt.Fprintln(stderr, "error: --dataset is required")
		return 2
	}
	if *rank <= 0 || *alpha <= 0 {
		fmt.Fprintln(stderr, "error: --rank and --alpha must be positive")
		return 2
	}
	if *evalCkpt == "" {
		if *saveEvery > 0 && *resume == "" {
			fmt.Fprintln(stderr, "error: --save-every requires --resume <checkpoint-path>")
			return 2
		}
		if cfg.Backend == "cpu" && (*resume != "" || *saveEvery > 0) {
			fmt.Fprintln(stderr, "error: --resume/--save-every require a Vulkan backend; remove them or use --backend auto/vulkan")
			return 2
		}
	}
	if lim := applyMemoryLimit(); lim > 0 && cfg.LogLevel != "quiet" {
		fmt.Fprintf(stderr, "go memory limit: %s (override with GOMEMLIMIT)\n", humanBytes(lim))
	}

	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	g, err := gguf.Open(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer g.Close()
	mc, err := modelcfg.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	vocab, err := tokenizer.FromGGUF(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if mc.Arch == "qwen4exp" {
		return cmdTrainQwen4(cfg, path, mc, vocab, datasets, *steps, *seqLen, *lr, *rank, *alpha,
			*accum, *warmup, *maxGrad, *seed, *out, *adapterOut, *valRatio, *subagents, *limit,
			*resume, *saveEvery, *evalCkpt, *deviceTrain, stdout, stderr)
	}
	fmt.Fprintf(stderr, "loading weights from %s...\n", path)
	w, err := qwen38.LoadFromGGUF(g, mc)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	loCfg := train.DefaultLoRA()
	loCfg.Rank = *rank
	loCfg.Alpha = float32(*alpha)

	if *evalCkpt != "" {
		return runEvalCheckpoint(g, w, loCfg, *evalCkpt, *out, stdout, stderr)
	}

	d, err := dataset.OpenAll(datasets, dataset.WithSubagents(*subagents))
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	recs, err := d.Sessions()
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if *limit > 0 && len(recs) > *limit {
		recs = recs[:*limit]
	}
	bo := dataset.DefaultBuildOptions()
	bo.MaxSeqLen = *seqLen
	bo.Render.Tools = d.Manifest.Tools
	exs, err := dataset.BuildExamples(vocab, recs, bo)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	if len(exs) == 0 {
		fmt.Fprintln(stderr, "error: no training examples built")
		return 1
	}
	toTrain := func(src []dataset.Example) []train.Example {
		out := make([]train.Example, len(src))
		for i, e := range src {
			mask := make([]bool, len(e.Mask))
			for j, m := range e.Mask {
				mask[j] = m != 0
			}
			out[i] = train.Example{Tokens: e.IDs, LossMask: mask}
		}
		return out
	}
	trainSet, valSet := dataset.Split(exs, *valRatio)
	data := toTrain(trainSet)
	valData := toTrain(valSet)

	opts := deviceTrainOpts{
		steps: *steps, accum: *accum, warmup: *warmup, maxGrad: *maxGrad, lr: *lr,
		seed: *seed, checkpoint: *checkpoint, adapterOut: *adapterOut, out: *out,
		resume: *resume, saveEvery: *saveEvery,
	}
	if cfg.Backend != "cpu" {
		need := modelBytes(g) + deviceTrainHeadroomBytes
		be, err := resolveBackend(need, cfg, stderr)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		if be != nil {
			defer be.Close()
			return runDeviceTrain(cfg, g, w, loCfg, data, valData, stdout, stderr, opts, be)
		}
		if *resume != "" || *saveEvery > 0 {
			fmt.Fprintln(stderr, "error: no Vulkan backend available, but --resume/--save-every require device checkpoints; remove them to train on CPU")
			return 1
		}
	}

	tm := train.NewQwenModel(w.Cfg, w, loCfg, uint64(*seed))
	fmt.Fprintf(stderr, "training: %d examples (%d val), %d adapters, %d trainable tensors\n",
		len(data), len(valSet), len(tm.Adapters()), len(tm.Params()))

	if len(valSet) > 0 {
		fmt.Fprintf(stderr, "val loss before: %.4f\n", meanLoss(tm, toTrain(valSet)))
	}

	params := tm.Params()
	o := train.NewAdamW(train.DefaultAdamW(float32(*lr)), params)
	sched := train.CosineSchedule(float32(*lr), float32(*lr)*0.1, *warmup, *steps)
	tr := &train.Trainer{Cfg: train.TrainerConfig{Steps: *steps, Accum: *accum, MaxGradNorm: float32(*maxGrad), LogEvery: 1, Seed: uint64(*seed)}}
	hist, err := tr.Run(tm, o, sched, data, func(step int, loss float32) {
		if cfg.LogLevel != "quiet" {
			fmt.Fprintf(stderr, "step %d/%d: loss %.4f lr %.2e\n", step+1, *steps, loss, sched(step))
		}
	})
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stdout, "steps: %d\n", len(hist))
	fmt.Fprintf(stdout, "initial_loss: %.4f\n", hist[0])
	fmt.Fprintf(stdout, "final_loss: %.4f\n", hist[len(hist)-1])
	if len(valSet) > 0 {
		fmt.Fprintf(stdout, "val_loss: %.4f\n", meanLoss(tm, toTrain(valSet)))
	}
	if *adapterOut != "" {
		if err := train.SaveCheckpoint(*adapterOut, params); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "wrote adapters: %s\n", *adapterOut)
	}
	if *out != "" {
		fmt.Fprintf(stderr, "merging adapters into %s...\n", *out)
		t0 := time.Now()
		if err := tm.WriteMerged(g, *out); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "wrote merged model: %s (%s)\n", *out, time.Since(t0).Round(time.Second))
	}
	return 0
}

// deviceTrainOpts bundles the flags shared by the host and device train paths.
type deviceTrainOpts struct {
	steps, accum, warmup int
	maxGrad, lr          float64
	seed                 int64
	checkpoint           bool
	adapterOut, out      string
	resume               string
	saveEvery            int
}

// deviceTrainHeadroomBytes is reserved on top of the model size when deciding
// whether a GPU can host a resident training run (F32 adapters, their AdamW
// moments and checkpointed activations).
const deviceTrainHeadroomBytes = 3 << 30

// runEvalCheckpoint loads a device-training checkpoint (LoRA params + optimizer
// state), copies the adapters into a host model, and streams a merged, type-
// preserving GGUF to out. It is CPU-only, so it can run alongside a live device
// training job without contending for GPU memory. Evaluate the merged model with
// the `evaluate` command (perplexity/tasks/refusal).
func runEvalCheckpoint(g *gguf.File, w *qwen38.Weights, loCfg train.LoRAConfig, ckptPath, out string, stdout, stderr io.Writer) int {
	ck, err := train.LoadDeviceCheckpoint(ckptPath)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	tm := train.NewQwenModel(w.Cfg, w, loCfg, 0)
	params := tm.Params()
	if len(ck.Params) != len(params) {
		fmt.Fprintf(stderr, "error: checkpoint has %d adapter tensors, model expects %d (LoRA rank/targets must match the run)\n", len(ck.Params), len(params))
		return 1
	}
	for i := range params {
		if len(ck.Params[i].F32) != len(params[i].F32) {
			fmt.Fprintf(stderr, "error: adapter tensor %d size mismatch\n", i)
			return 1
		}
		copy(params[i].F32, ck.Params[i].F32)
	}
	fmt.Fprintf(stderr, "checkpoint %s: step %d, %d adapter tensors\n", ckptPath, ck.Step, len(ck.Params))
	if out == "" {
		fmt.Fprintln(stderr, "no --out given; nothing written (pass --out <file.gguf> to merge for evaluation)")
		return 0
	}
	t0 := time.Now()
	if err := tm.WriteMerged(g, out); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stdout, "wrote merged model: %s (%s)\n", out, time.Since(t0).Round(time.Second))
	fmt.Fprintf(stderr, "evaluate it with: qwen-trainer --model %s evaluate --perplexity <corpus.txt> [--tasks <tasks.jsonl>]\n", out)
	return 0
}

// runDeviceTrain runs the fully-resident Vulkan QLoRA training path. The caller
// owns and closes be.
func runDeviceTrain(cfg *Config, g *gguf.File, w *qwen38.Weights, loCfg train.LoRAConfig, data, valData []train.Example, stdout, stderr io.Writer, o deviceTrainOpts, be compute.Backend) int {
	dm, err := train.NewDeviceModel(be, w.Cfg, w, loCfg, uint64(o.seed))
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	// The device model owns device copies of every frozen weight; the host
	// copies are only needed for the final merge, which re-reads them from the
	// GGUF. Release them now so the long run does not carry the whole model in
	// host RAM on top of the device buffers and optimizer state.
	w.FreeRaw()
	runtime.GC()
	debug.FreeOSMemory()
	if cfg.LogLevel != "quiet" {
		logMemory(stderr, "device model resident")
	}
	dm.Checkpoint = o.checkpoint
	opt, err := train.NewDeviceAdamW(be, train.DefaultAdamW(float32(o.lr)), dm.AdapterLins())
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	startStep := 0
	if o.resume != "" {
		if _, statErr := os.Stat(o.resume); statErr == nil {
			startStep, err = dm.LoadDeviceState(o.resume, opt)
			if err != nil {
				fmt.Fprintln(stderr, "error: resume:", err)
				return 1
			}
			fmt.Fprintf(stderr, "resumed from %s at step %d\n", o.resume, startStep)
		} else if o.saveEvery <= 0 {
			fmt.Fprintf(stderr, "note: %s does not exist; starting a fresh run\n", o.resume)
		}
	} else if o.saveEvery > 0 {
		fmt.Fprintln(stderr, "error: --save-every requires --resume <checkpoint-path>")
		return 1
	}
	if startStep >= o.steps {
		fmt.Fprintf(stderr, "error: checkpoint step %d >= --steps %d; nothing to do\n", startStep, o.steps)
		return 1
	}

	fmt.Fprintf(stderr, "device training: %d examples (%d val), %d adapters, steps %d..%d\n",
		len(data), len(valData), len(dm.AdapterLins()), startStep, o.steps)
	if len(valData) > 0 {
		if vl, err := dm.EvalLoss(valData); err == nil {
			fmt.Fprintf(stderr, "val loss before: %.4f\n", vl)
		}
	}

	tr := &train.DeviceTrainer{
		Model: dm, Opt: opt,
		Cfg: train.DeviceTrainerConfig{Steps: o.steps, StartStep: startStep, Accum: o.accum, MaxGradNorm: float32(o.maxGrad)},
	}
	sched := train.CosineSchedule(float32(o.lr), float32(o.lr)*0.1, o.warmup, o.steps)

	runStart := time.Now()
	last := runStart
	var stepTimes []time.Duration

	stPath := status.Path(cfg.StatusFile)
	st := status.New("train", cfg.Model, o.steps, "step")
	st.Phase = "training"
	st.Done = startStep
	st.CheckpointPath = o.resume
	st.CheckpointEvery = o.saveEvery
	if o.saveEvery > 0 {
		st.CheckpointTotal = (o.steps + o.saveEvery - 1) / o.saveEvery
		st.CheckpointDone = startStep / o.saveEvery
	} else {
		st.CheckpointTotal = 1
	}
	st.Message = fmt.Sprintf("training steps %d..%d", startStep, o.steps)
	sw := status.NewWriter(stPath, st)
	if sw.Err() != nil {
		fmt.Fprintf(stderr, "warning: cannot write status file %s: %v\n", stPath, sw.Err())
	}
	var bestLoss float32

	onStep := func(step int, loss float32) {
		now := time.Now()
		dt := now.Sub(last)
		last = now
		stepTimes = append(stepTimes, dt)
		if o.saveEvery > 0 && (step+1)%o.saveEvery == 0 && o.resume != "" {
			if err := dm.SaveDeviceState(o.resume, opt); err != nil {
				fmt.Fprintf(stderr, "warning: checkpoint save failed: %v\n", err)
			} else {
				st.CheckpointDone++
				if cfg.LogLevel != "quiet" {
					fmt.Fprintf(stderr, "checkpoint saved at step %d\n", step+1)
					logMemory(stderr, fmt.Sprintf("checkpoint step %d", step+1))
				}
			}
		}

		done := step + 1 - startStep
		elapsed := now.Sub(runStart)
		var remaining time.Duration
		if done > 0 {
			remaining = time.Duration(float64(o.steps-(step+1)) * elapsed.Seconds() / float64(done) * float64(time.Second))
		}
		if bestLoss == 0 || loss < bestLoss {
			bestLoss = loss
		}
		st.Done = step + 1
		st.Loss = float64(loss)
		st.BestLoss = float64(bestLoss)
		st.LR = float64(sched(step))
		st.ETASeconds = remaining.Seconds()
		st.Message = fmt.Sprintf("step %d/%d  loss %.4f  lr %.2e", step+1, o.steps, loss, sched(step))
		sw.Save()

		if cfg.LogLevel == "quiet" {
			return
		}
		fmt.Fprintf(stderr, "step %d/%d: loss %.4f lr %.2e  %s/step  elapsed %s  eta %s\n",
			step+1, o.steps, loss, sched(step),
			dt.Round(time.Millisecond), elapsed.Round(time.Second), remaining.Round(time.Second))
	}
	hist, err := tr.Run(data, sched, onStep)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		sw.Finish("failed")
		return 1
	}
	st.CheckpointDone = st.CheckpointTotal
	st.Phase = "merging"
	st.Message = "training complete; writing outputs"
	sw.Save()
	if vb, ok := be.(*vulkan.Backend); ok {
		if st := vb.Stats(); st.PeakDeviceBytes > 0 {
			fmt.Fprintf(stderr, "peak device memory: %s\n", humanBytes(int64(st.PeakDeviceBytes)))
		}
	}
	if len(hist) == 0 {
		fmt.Fprintln(stderr, "error: no steps run")
		return 1
	}
	fmt.Fprintf(stdout, "steps: %d\n", len(hist))
	fmt.Fprintf(stdout, "initial_loss: %.4f\n", hist[0])
	fmt.Fprintf(stdout, "final_loss: %.4f\n", hist[len(hist)-1])
	fmt.Fprintf(stdout, "wall_time: %s\n", time.Since(runStart).Round(time.Second))
	if len(valData) > 0 {
		if vl, err := dm.EvalLoss(valData); err == nil {
			fmt.Fprintf(stdout, "val_loss: %.4f\n", vl)
		}
	}
	if o.resume != "" {
		// Reclaim the Go heap before the final streaming writes so their peak
		// does not stack on top of a heap the 1000-step run already grew.
		runtime.GC()
		debug.FreeOSMemory()
		if err := dm.SaveDeviceState(o.resume, opt); err != nil {
			fmt.Fprintln(stderr, "error: final checkpoint save:", err)
			return 1
		}
		fmt.Fprintf(stdout, "checkpoint: %s\n", o.resume)
		logMemory(stderr, "after final checkpoint")
	}
	if o.adapterOut != "" {
		if err := dm.SyncAdapters(); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		if err := train.SaveCheckpoint(o.adapterOut, dm.Params()); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		fmt.Fprintf(stdout, "wrote adapters: %s\n", o.adapterOut)
	}
	if o.out != "" {
		fmt.Fprintf(stderr, "merging %d adapters into %s...\n", len(dm.AdapterLins()), o.out)
		runtime.GC()
		debug.FreeOSMemory()
		logMemory(stderr, "before merge")
		t0 := time.Now()
		total := len(g.Tensors)
		st.Phase = "merging"
		st.Unit = "tensor"
		st.Done = 0
		st.Total = total
		st.Message = "writing merged GGUF"
		sw.Save()
		progress := func(done, total int) {
			if done%10 == 0 || done == total {
				st.Done = done
				st.Message = fmt.Sprintf("merging tensors %d/%d", done, total)
				sw.Save()
			}
			if cfg.LogLevel != "quiet" && (done%100 == 0 || done == total) {
				fmt.Fprintf(stderr, "merging tensors %d/%d\n", done, total)
			}
		}
		if err := dm.WriteMergedProgress(g, o.out, progress); err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		logMemory(stderr, "after merge")
		fmt.Fprintf(stdout, "wrote merged model: %s (%s)\n", o.out, time.Since(t0).Round(time.Second))
	}
	sw.Finish("done")
	return 0
}

func meanLoss(tm train.Model, data []train.Example) float32 {
	if len(data) == 0 {
		return 0
	}
	var sum float32
	for _, ex := range data {
		l, _, err := tm.ForwardBackward(ex)
		if err != nil {
			continue
		}
		sum += l
	}
	return sum / float32(len(data))
}

func avg(n, d int) float64 {
	if d == 0 {
		return 0
	}
	return float64(n) / float64(d)
}

func ratio(n, d int) float64 {
	if d == 0 {
		return 0
	}
	return float64(n) / float64(d)
}

func cmdGPUInfo(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("gpu-info", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&cfg.LogLevel, "log-level", cfg.LogLevel, "quiet|info|debug")
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	b, err := vulkan.New()
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer b.Close()
	caps := b.Capabilities()
	fmt.Fprintf(stdout, "backend:        %s\n", caps.Name)
	fmt.Fprintf(stdout, "fp16:           %v\n", caps.FP16)
	fmt.Fprintf(stdout, "bf16:           %v\n", caps.BF16)
	fmt.Fprintf(stdout, "fp32 atomics:   %v\n", caps.Float32Atomics)
	fmt.Fprintf(stdout, "host fallback:  %v\n", caps.HostFallback)
	fmt.Fprintf(stdout, "max buffer:     %d\n", caps.MaxBufferSize)
	fmt.Fprintf(stdout, "memory:         %s (%d bytes)\n", humanBytes(int64(caps.MemoryBytes)), caps.MemoryBytes)
	fmt.Fprintf(stdout, "timestamp tick: %.4g ns\n", caps.TimestampPeriod)
	fmt.Fprintf(stdout, "\ndevices (QWEN38_VK_DEVICE selects one by index or name):\n")
	for _, d := range b.DeviceList() {
		mark := " "
		if d.Selected {
			mark = "*"
		}
		fmt.Fprintf(stdout, " %s [%d] %-10s %s (%s)\n", mark, d.Index, d.Type, d.Name, humanBytes(int64(d.MemoryBytes)))
	}
	return 0
}

func cmdInspect(cfg *Config, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(stderr)
	cfg.RegisterCommonFlags(fs)
	if err := fs.Parse(cfg.Args); err != nil {
		return 2
	}
	if err := cfg.RequireModel(); err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	path, err := resolveModel(cfg, stderr)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	g, err := gguf.OpenSetPath(path)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer g.Close()

	rep, err := modelcfg.NewReportSet(g)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	fmt.Fprintf(stdout, "File: %s\n", path)
	if len(g.Files) > 1 {
		fmt.Fprintf(stdout, "Shards: %d\n", len(g.Files))
	}
	fmt.Fprintln(stdout)
	fmt.Fprint(stdout, rep.String())
	if len(rep.Unsupported) > 0 {
		return 3
	}
	return 0
}

// resolveModel returns the model path, downloading the default artifact when
// missing and downloads are enabled.
func resolveModel(cfg *Config, stderr io.Writer) (string, error) {
	if st, err := os.Stat(cfg.Model); err == nil && !st.IsDir() {
		return cfg.Model, nil
	}
	if !cfg.Download {
		return "", fmt.Errorf("model %s not found and downloads are disabled", cfg.Model)
	}
	size, sha := int64(0), ""
	if cfg.File == hf.DefaultFile {
		size, sha = hf.DefaultSize, hf.DefaultSHA256
	}
	c := newHFClient(cfg, stderr)
	ctx := context.Background()
	if size == 0 || sha == "" {
		s, h, err := c.FileInfo(ctx, cfg.Repo, cfg.File)
		if err != nil {
			return "", fmt.Errorf("model %s not found and file info lookup failed: %w", cfg.Model, err)
		}
		size, sha = s, h
	}
	fmt.Fprintf(stderr, "Model not found, downloading %s/%s (%s) -> %s\n", cfg.Repo, cfg.File, humanBytes(size), cfg.Model)
	if err := c.Download(ctx, cfg.Repo, cfg.File, cfg.Model, sha); err != nil {
		return "", err
	}
	fmt.Fprintln(stderr)
	return cfg.Model, nil
}

func humanBytes(b int64) string {
	f := float64(b)
	const unit = 1024.0
	switch {
	case f >= unit*unit*unit:
		return fmt.Sprintf("%.2f GiB", f/(unit*unit*unit))
	case f >= unit*unit:
		return fmt.Sprintf("%.2f MiB", f/(unit*unit))
	case f >= unit:
		return fmt.Sprintf("%.2f KiB", f/unit)
	default:
		return fmt.Sprintf("%d B", b)
	}
}

// gpuHeadroomBytes is reserved on top of the model size for activations, scratch
// and the KV/recurrent state when deciding whether the GPU has enough memory.
const gpuHeadroomBytes = 2 << 30

// modelBytes returns the total on-disk size of a GGUF's tensor data.
func modelBytes(g *gguf.File) uint64 {
	var n uint64
	for _, t := range g.Tensors {
		if sz, err := t.ByteSize(); err == nil {
			n += uint64(sz)
		}
	}
	return n
}

func fileModelBytes(path string) uint64 {
	g, err := gguf.Open(path)
	if err != nil {
		return 0
	}
	defer g.Close()
	return modelBytes(g)
}

// resolveBackend selects the compute backend from cfg.Backend. auto returns a
// Vulkan backend when one is present and large enough, otherwise nil (CPU
// fallback). cpu always returns nil. vulkan returns an error when Vulkan is
// unavailable or the model does not fit. The caller owns a non-nil backend and
// must Close it.
// trimBackendPool releases cached one-off upload buffers when the backend
// supports it, so the training loop can reuse the pool for its own shapes.
func trimBackendPool(be compute.Backend, poolCap uint64) {
	type poolTrimmer interface{ TrimPool() }
	if err := be.Sync(); err != nil {
		return
	}
	if t, ok := be.(poolTrimmer); ok {
		t.TrimPool()
	}
	// Keep enough recycled activation buffers for a whole MoE batch so the
	// training loop does not churn vkAllocateMemory/vkFreeMemory per expert.
	if c, ok := be.(interface{ SetPoolCap(uint64) }); ok {
		c.SetPoolCap(poolCap)
	}
}

func resolveBackend(needBytes uint64, cfg *Config, stderr io.Writer) (compute.Backend, error) {
	if cfg.Backend == "cpu" {
		if cfg.LogLevel != "quiet" {
			fmt.Fprintln(stderr, "backend: cpu (forced)")
		}
		return nil, nil
	}
	be, err := vulkan.New()
	if err != nil {
		if cfg.Backend == "vulkan" {
			return nil, fmt.Errorf("vulkan backend requested but unavailable: %w", err)
		}
		if cfg.LogLevel != "quiet" {
			fmt.Fprintf(stderr, "gpu: unavailable (%v); using CPU\n", err)
		}
		return nil, nil
	}
	caps := be.Capabilities()
	if caps.MemoryBytes > 0 && caps.MemoryBytes < needBytes {
		be.Close()
		if cfg.Backend == "vulkan" {
			return nil, fmt.Errorf("vulkan backend requested but %s has %s, need ~%s",
				caps.Name, humanBytes(int64(caps.MemoryBytes)), humanBytes(int64(needBytes)))
		}
		if cfg.LogLevel != "quiet" {
			fmt.Fprintf(stderr, "gpu: %s has %s, need ~%s; using CPU\n",
				caps.Name, humanBytes(int64(caps.MemoryBytes)), humanBytes(int64(needBytes)))
		}
		return nil, nil
	}
	if cfg.LogLevel != "quiet" {
		fmt.Fprintf(stderr, "gpu: using %s (%s)\n", caps.Name, humanBytes(int64(caps.MemoryBytes)))
	}
	return be, nil
}
