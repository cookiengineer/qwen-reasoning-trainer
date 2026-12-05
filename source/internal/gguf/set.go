package gguf

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// Set is a logical GGUF model made of one or more physical shards. A sharded
// GGUF stores split.no/split.count in every header and assigns each tensor to
// exactly one shard, while the metadata (including the tokenizer tables) is
// repeated in every shard. Set presents the shards as one tensor namespace so
// readers and writers do not need to care where a tensor lives.
type Set struct {
	Files   []*File
	KVs     []KV
	Tensors []*TensorInfo

	byName map[string]*TensorInfo
	owners map[*TensorInfo]*File
}

// OpenSet opens the shards at the given paths and validates that they form one
// model. The first path should normally be shard 1.
func OpenSet(paths ...string) (*Set, error) {
	if len(paths) == 0 {
		return nil, fmt.Errorf("gguf: OpenSet: no paths")
	}
	files := make([]*File, 0, len(paths))
	for _, path := range paths {
		g, err := Open(path)
		if err != nil {
			for _, f := range files {
				_ = f.Close()
			}
			return nil, err
		}
		files = append(files, g)
	}
	s, err := newSet(files)
	if err != nil {
		for _, f := range files {
			_ = f.Close()
		}
		return nil, err
	}
	return s, nil
}

// NewSet combines already-open GGUF files into one logical model.
func NewSet(files []*File) (*Set, error) {
	if len(files) == 0 {
		return nil, fmt.Errorf("gguf: NewSet: no files")
	}
	return newSet(files)
}

func newSet(files []*File) (*Set, error) {
	first := files[0]
	arch, _ := first.Str("general.architecture")
	count := len(files)
	if v, ok := first.Uint("split.count"); ok && v > 0 {
		count = int(v)
	}
	if count != len(files) {
		return nil, fmt.Errorf("gguf: split.count is %d but %d shard(s) were opened", count, len(files))
	}
	seen := map[int]bool{}
	for _, g := range files {
		no, ok := g.Int("split.no")
		if !ok {
			no = 0
		}
		if no < 0 || int(no) >= len(files) || seen[int(no)] {
			return nil, fmt.Errorf("gguf: invalid or duplicate split.no %d", no)
		}
		seen[int(no)] = true
		if a, _ := g.Str("general.architecture"); arch != "" && a != "" && a != arch {
			return nil, fmt.Errorf("gguf: architecture mismatch: %q vs %q", arch, a)
		}
	}

	// Order by split.no so tensor order is deterministic regardless of the
	// order the caller passed the paths in.
	ordered := make([]*File, len(files))
	for _, g := range files {
		no, ok := g.Int("split.no")
		if !ok {
			no = 0
		}
		ordered[int(no)] = g
	}

	s := &Set{
		Files:  ordered,
		KVs:    append([]KV(nil), first.KVs...),
		byName: map[string]*TensorInfo{},
		owners: map[*TensorInfo]*File{},
	}
	for _, g := range ordered {
		for _, ti := range g.Tensors {
			if _, dup := s.byName[ti.Name]; dup {
				return nil, fmt.Errorf("gguf: duplicate tensor %q across shards", ti.Name)
			}
			s.byName[ti.Name] = ti
			s.owners[ti] = g
			s.Tensors = append(s.Tensors, ti)
		}
	}
	return s, nil
}

var shardNameRe = regexp.MustCompile(`^(.*)-(\d+)-of-(\d+)\.gguf$`)

// OpenSetPath opens a model given a shard path, a shard directory, or a single
// unsharded GGUF. For a shard path it discovers the sibling shards by the
// standard -NNNNN-of-MMMMM.gguf naming convention.
func OpenSetPath(path string) (*Set, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.IsDir() {
		return openSetDir(path)
	}
	return openSetShard(path)
}

func openSetShard(path string) (*Set, error) {
	dir := filepath.Dir(path)
	base := filepath.Base(path)
	m := shardNameRe.FindStringSubmatch(base)
	if m == nil {
		// A single unsharded file, or a renamed shard. If its header says it is
		// part of a split, try to discover the standard sibling names anyway.
		g, err := Open(path)
		if err != nil {
			return nil, err
		}
		count, _ := g.Uint("split.count")
		if count <= 1 {
			return newSet([]*File{g})
		}
		_ = g.Close()
		return nil, fmt.Errorf("gguf: %s declares split.count=%d but does not use the -NNNNN-of-MMMMM.gguf naming convention; pass all shards explicitly", path, count)
	}
	prefix := m[1]
	count, err := strconv.Atoi(m[3])
	if err != nil || count <= 0 {
		return nil, fmt.Errorf("gguf: invalid shard count in %q", base)
	}
	width := len(m[2])
	paths := make([]string, count)
	for i := 1; i <= count; i++ {
		name := fmt.Sprintf("%s-%0*d-of-%0*d.gguf", prefix, width, i, width, count)
		paths[i-1] = filepath.Join(dir, name)
	}
	return OpenSet(paths...)
}

func openSetDir(dir string) (*Set, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	type candidate struct {
		path  string
		first int
		count int
		width int
	}
	var candidates []candidate
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		m := shardNameRe.FindStringSubmatch(e.Name())
		if m == nil {
			continue
		}
		no, err1 := strconv.Atoi(m[2])
		count, err2 := strconv.Atoi(m[3])
		if err1 != nil || err2 != nil || no != 1 {
			continue
		}
		candidates = append(candidates, candidate{
			path:  filepath.Join(dir, e.Name()),
			first: no,
			count: count,
			width: len(m[2]),
		})
	}
	if len(candidates) == 1 {
		c := candidates[0]
		paths := make([]string, c.count)
		prefix := shardNameRe.FindStringSubmatch(filepath.Base(c.path))[1]
		for i := 1; i <= c.count; i++ {
			name := fmt.Sprintf("%s-%0*d-of-%0*d.gguf", prefix, c.width, i, c.width, c.count)
			paths[i-1] = filepath.Join(dir, name)
		}
		return OpenSet(paths...)
	}
	if len(candidates) > 1 {
		names := make([]string, len(candidates))
		for i, c := range candidates {
			names[i] = filepath.Base(c.path)
		}
		sort.Strings(names)
		return nil, fmt.Errorf("gguf: %s contains multiple shard sets: %v", dir, names)
	}
	// Fall back to a single unsharded GGUF.
	var ggufs []string
	for _, e := range entries {
		if !e.IsDir() && filepath.Ext(e.Name()) == ".gguf" {
			ggufs = append(ggufs, filepath.Join(dir, e.Name()))
		}
	}
	if len(ggufs) == 1 {
		return openSetShard(ggufs[0])
	}
	return nil, fmt.Errorf("gguf: no shard set found in %s", dir)
}

// Get returns the metadata value for key. The metadata is taken from shard 1.
func (s *Set) Get(key string) (Value, bool) {
	for _, kv := range s.KVs {
		if kv.Key == key {
			return kv.Value, true
		}
	}
	return Value{}, false
}

// Uint returns a metadata value coerced to uint64.
func (s *Set) Uint(key string) (uint64, bool) {
	v, ok := s.Get(key)
	if !ok {
		return 0, false
	}
	return v.AsUint()
}

// Int returns a metadata value coerced to int64.
func (s *Set) Int(key string) (int64, bool) {
	v, ok := s.Get(key)
	if !ok {
		return 0, false
	}
	return v.AsInt()
}

// Float returns a metadata value coerced to float64.
func (s *Set) Float(key string) (float64, bool) {
	v, ok := s.Get(key)
	if !ok {
		return 0, false
	}
	return v.AsFloat()
}

// Str returns a string metadata value.
func (s *Set) Str(key string) (string, bool) {
	v, ok := s.Get(key)
	if !ok || v.Type != ValueTypeString {
		return "", false
	}
	return v.String, true
}

// Strings returns a string-array metadata value.
func (s *Set) Strings(key string) ([]string, bool) {
	v, ok := s.Get(key)
	if !ok || v.Type != ValueTypeArray {
		return nil, false
	}
	out := make([]string, 0, len(v.Array))
	for _, e := range v.Array {
		if e.Type != ValueTypeString {
			return nil, false
		}
		out = append(out, e.String)
	}
	return out, true
}

// TensorList returns the tensors of the set in shard order.
func (s *Set) TensorList() []*TensorInfo { return s.Tensors }

// TensorList returns the tensors of the file.
func (g *File) TensorList() []*TensorInfo { return g.Tensors }

// Close closes all shard files.
func (s *Set) Close() error {
	var first error
	for _, f := range s.Files {
		if err := f.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

// Size returns the total on-disk size of all shards.
func (s *Set) Size() int64 {
	var n int64
	for _, f := range s.Files {
		n += f.Size()
	}
	return n
}

// Tensor returns the tensor info for name.
func (s *Set) Tensor(name string) (*TensorInfo, bool) {
	t, ok := s.byName[name]
	return t, ok
}

func (s *Set) owner(t *TensorInfo) (*File, error) {
	if f, ok := s.owners[t]; ok {
		return f, nil
	}
	if t == nil {
		return nil, fmt.Errorf("gguf: nil tensor")
	}
	return nil, fmt.Errorf("gguf: tensor %q does not belong to this set", t.Name)
}

// ReadTensor reads and returns the raw bytes of a tensor from its shard.
func (s *Set) ReadTensor(t *TensorInfo) ([]byte, error) {
	f, err := s.owner(t)
	if err != nil {
		return nil, err
	}
	return f.ReadTensor(t)
}

// CopyTensor streams a tensor's raw bytes to w from its shard.
func (s *Set) CopyTensor(t *TensorInfo, w io.Writer) error {
	f, err := s.owner(t)
	if err != nil {
		return err
	}
	return f.CopyTensor(t, w)
}

// ReadTensorF32 reads a tensor and dequantizes it to float32.
func (s *Set) ReadTensorF32(t *TensorInfo) ([]float32, error) {
	raw, err := s.ReadTensor(t)
	if err != nil {
		return nil, err
	}
	return quant.Dequant(t.Type, raw, t.NumElements())
}

// MergeToFile writes all metadata and tensors of the set to one unsharded GGUF
// file. Split metadata is removed, so the output is a normal single-file model.
// Tensor data is streamed, never held in memory as a whole.
func (s *Set) MergeToFile(path string, progress func(done, total int)) error {
	kvs := make([]KV, 0, len(s.KVs))
	for _, kv := range s.KVs {
		switch kv.Key {
		case "split.no", "split.count", "split.tensors.count":
			continue
		}
		kvs = append(kvs, kv)
	}
	tensors := make([]StreamTensor, len(s.Tensors))
	for i, ti := range s.Tensors {
		ti := ti
		size, err := ti.ByteSize()
		if err != nil {
			return err
		}
		tensors[i] = StreamTensor{
			Name: ti.Name,
			Dims: append([]uint64(nil), ti.Dims...),
			Type: ti.Type,
			Size: size,
			Write: func(w io.Writer) error {
				return s.CopyTensor(ti, w)
			},
		}
	}
	return WriteStreamToFileProgress(path, kvs, tensors, progress)
}
