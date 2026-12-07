package train

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"unsafe"

	"github.com/cookiengineer/qwen-reasoning-trainer/internal/compute"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/fsutil"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/model/qwen4"
	"github.com/cookiengineer/qwen-reasoning-trainer/internal/quant"
)

// qwen4ChunkStateVersion is bumped whenever the chunk-state layout changes.
const (
	qwen4ChunkStateMagic      = "QWCHNK1\n"
	qwen4ChunkStateVersion    = 4
	qwen4ChunkTrainingMagic   = "QWCHKT1\n"
	qwen4ChunkTrainingVersion = 4

	chunkKindNone = 0
	chunkKindAttn = 1
	chunkKindGDN  = 2
)

// ChunkTrainMeta is the token position at a chunk-granular training checkpoint.
type ChunkTrainMeta struct {
	Step    int
	Example int
	Offset  int
}

// chunkStateWriter serialises chunk state without building a host copy of the
// whole model state. Every tensor is uploaded/downloaded one at a time.
type chunkStateWriter struct {
	w   io.Writer
	err error
}

func (s *chunkStateWriter) bytes(p []byte) {
	if s.err != nil {
		return
	}
	_, s.err = s.w.Write(p)
}
func (s *chunkStateWriter) u32(v uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	s.bytes(b[:])
}
func (s *chunkStateWriter) i32(v int32) { s.u32(uint32(v)) }
func (s *chunkStateWriter) u64(v uint64) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	s.bytes(b[:])
}
func (s *chunkStateWriter) f32s(v []float32) {
	s.u64(uint64(len(v)))
	if s.err != nil || len(v) == 0 {
		return
	}
	s.bytes(f32Bytes(v))
}

// chunkKVStream is the raw K/V cache checkpoint chunk size. Large enough to
// amortise syscalls, small enough that neither side needs a full-cache host copy.
const chunkKVStream = 64 << 20

// kvCache streams a quantized cache region to the writer in bounded chunks.
func (s *chunkStateWriter) kvCache(kv compute.Qwen4KVBackend, cache compute.Buffer, total int) {
	s.u64(uint64(total))
	if s.err != nil || total <= 0 {
		return
	}
	for off := 0; off < total; off += chunkKVStream {
		n := total - off
		if n > chunkKVStream {
			n = chunkKVStream
		}
		raw, err := kv.ReadKV(cache, off, n)
		if err != nil {
			s.err = err
			return
		}
		s.bytes(raw)
	}
}

// blob writes a host byte slice in bounded chunks so a 10 GiB cache never
// becomes one giant Write call.
func (s *chunkStateWriter) blob(data []byte) {
	s.u64(uint64(len(data)))
	if s.err != nil {
		return
	}
	for off := 0; off < len(data); off += chunkKVStream {
		end := off + chunkKVStream
		if end > len(data) {
			end = len(data)
		}
		s.bytes(data[off:end])
	}
}

type chunkStateReader struct {
	r   io.Reader
	err error
}

func (s *chunkStateReader) read(p []byte) {
	if s.err != nil {
		return
	}
	_, s.err = io.ReadFull(s.r, p)
}
func (s *chunkStateReader) u32() uint32 {
	var b [4]byte
	s.read(b[:])
	return binary.LittleEndian.Uint32(b[:])
}
func (s *chunkStateReader) i32() int32 { return int32(s.u32()) }
func (s *chunkStateReader) u64() uint64 {
	var b [8]byte
	s.read(b[:])
	return binary.LittleEndian.Uint64(b[:])
}
func (s *chunkStateReader) f32s() []float32 {
	n := s.u64()
	if s.err != nil || n == 0 {
		return nil
	}
	maxInt := uint64(^uint(0)>>1) / 4
	if n > maxInt {
		s.err = fmt.Errorf("train: chunk tensor too large (%d floats)", n)
		return nil
	}
	raw := make([]byte, int(n)*4)
	s.read(raw)
	if s.err != nil {
		return nil
	}
	out := make([]float32, int(n))
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(raw)), raw)
	return out
}

// kvCacheInto streams a quantized cache region from the reader into the cache.
func (s *chunkStateReader) kvCacheInto(kv compute.Qwen4KVBackend, cache compute.Buffer, want int) {
	n := int(s.u64())
	if s.err != nil {
		return
	}
	if n != want {
		s.err = fmt.Errorf("train: quantized KV cache size %d, want %d", n, want)
		return
	}
	if n == 0 {
		return
	}
	buf := make([]byte, chunkKVStream)
	for off := 0; off < n; off += len(buf) {
		m := n - off
		if m > len(buf) {
			m = len(buf)
		}
		s.read(buf[:m])
		if s.err != nil {
			return
		}
		if err := kv.WriteKV(cache, off, buf[:m]); err != nil {
			s.err = err
			return
		}
	}
}

// blobInto reads a host byte blob into dst.
func (s *chunkStateReader) blobInto(dst []byte, want int) {
	n := int(s.u64())
	if s.err != nil {
		return
	}
	if n != want || n > len(dst) {
		s.err = fmt.Errorf("train: host KV cache size %d, want %d", n, want)
		return
	}
	if n > 0 {
		s.read(dst[:n])
	}
}

func chunkDownloadView(be compute.Backend, buf compute.Buffer, dims []int) ([]float32, error) {
	if buf == nil || len(dims) == 0 {
		return nil, nil
	}
	n := 1
	for _, d := range dims {
		n *= d
	}
	if n == 0 {
		return nil, nil
	}
	viewer, ok := be.(compute.WeightViewBackend)
	if !ok {
		return nil, fmt.Errorf("train: backend lacks weight views")
	}
	view, err := viewer.WeightView(buf, 0, dims)
	if err != nil {
		return nil, err
	}
	t, err := be.Download(view)
	if err != nil {
		return nil, err
	}
	return t.F32, nil
}

func chunkUploadView(be compute.Backend, buf compute.Buffer, dims []int, vals []float32) error {
	if len(vals) == 0 {
		return nil
	}
	n := 1
	for _, d := range dims {
		n *= d
	}
	if n != len(vals) {
		return fmt.Errorf("train: chunk restore size mismatch %d != %d", len(vals), n)
	}
	viewer, ok := be.(compute.WeightViewBackend)
	if !ok {
		return fmt.Errorf("train: backend lacks weight views")
	}
	view, err := viewer.WeightView(buf, 0, dims)
	if err != nil {
		return err
	}
	return uploadInto(be, view, &compute.Tensor{Dims: dims, F32: vals})
}

// chunkSeqLen reports the common prefix length held by the attention caches.
func (m *DeviceQwen4Model) chunkSeqLen() (int, error) {
	if m.ChunkSize <= 0 {
		return 0, fmt.Errorf("train: chunked training is disabled")
	}
	seq := -1
	check := func(d *DeviceQwen4Attention) error {
		if d == nil {
			return nil
		}
		if !d.chunked {
			return fmt.Errorf("train: attention chunk state is not initialised")
		}
		if d.kvHost {
			if d.kvQuant == quant.TypeQ8_0 {
				per := hostKVRowBytes(d.cfg.HeadDim, d.cfg.NHeadKV)
				if len(d.kHost.raw) < d.kvLen*per || len(d.vHost.raw) < d.kvLen*per {
					return fmt.Errorf("train: host Q8 KV cache is short for %d tokens", d.kvLen)
				}
			} else {
				row := d.cfg.HeadDim * d.cfg.NHeadKV
				if len(d.kHost.f32) < row*d.kvLen || len(d.vHost.f32) < row*d.kvLen {
					return fmt.Errorf("train: host F32 KV cache is short for %d tokens", d.kvLen)
				}
			}
		} else if d.kCache == nil {
			return fmt.Errorf("train: attention chunk state is not initialised")
		}
		if seq < 0 {
			seq = d.kvLen
		} else if seq != d.kvLen {
			return fmt.Errorf("train: attention chunk lengths differ (%d != %d)", seq, d.kvLen)
		}
		return nil
	}
	for _, l := range m.layers {
		if err := check(l.attn); err != nil {
			return 0, err
		}
	}
	if m.mtp != nil && m.MTPWeight > 0 {
		if err := check(m.mtp.attn); err != nil {
			return 0, err
		}
	}
	if seq < 0 {
		return 0, fmt.Errorf("train: model has no attention chunk state")
	}
	return seq, nil
}

func saveChunkAttention(w *chunkStateWriter, d *DeviceQwen4Attention) {
	hd, nKV := d.cfg.HeadDim, d.cfg.NHeadKV
	w.u32(uint32(d.kvLen))
	kind := uint32(0)
	if d.kvHost {
		if d.kvQuant == quant.TypeQ8_0 {
			kind = 3
		} else {
			kind = 1
		}
	} else if d.kvQuant == quant.TypeQ8_0 {
		kind = 2
	}
	w.u32(kind)
	if d.kvLen > 0 {
		switch kind {
		case 0:
			k, err := chunkDownloadView(d.be, d.kCache, []int{hd, nKV, d.kvLen})
			if err != nil {
				w.err = err
				return
			}
			w.f32s(k)
			v, err := chunkDownloadView(d.be, d.vCache, []int{hd, nKV, d.kvLen})
			if err != nil {
				w.err = err
				return
			}
			w.f32s(v)
		case 1:
			row := hd * nKV
			if len(d.kHost.f32) < row*d.kvLen || len(d.vHost.f32) < row*d.kvLen {
				w.err = fmt.Errorf("train: host F32 KV cache is short for %d tokens", d.kvLen)
				return
			}
			w.f32s(d.kHost.f32[:row*d.kvLen])
			w.f32s(d.vHost.f32[:row*d.kvLen])
		case 2:
			kv, ok := d.be.(compute.Qwen4KVBackend)
			if !ok {
				w.err = fmt.Errorf("train: backend lacks Qwen4KVBackend")
				return
			}
			total := d.kvLen * nKV * (hd / 32) * 34
			w.kvCache(kv, d.kCache, total)
			w.kvCache(kv, d.vCache, total)
		case 3:
			per := hostKVRowBytes(hd, nKV)
			total := d.kvLen * per
			if len(d.kHost.raw) < total || len(d.vHost.raw) < total {
				w.err = fmt.Errorf("train: host Q8 KV cache is short for %d tokens", d.kvLen)
				return
			}
			w.blob(d.kHost.raw[:total])
			w.blob(d.vHost.raw[:total])
		}
	} else {
		if kind == 2 || kind == 3 {
			w.u64(0)
			w.u64(0)
		} else {
			w.f32s(nil)
			w.f32s(nil)
		}
	}
	qsa := d.qsa
	has := d.hasQSA && qsa != nil && qsa.pooled != nil
	if !has {
		w.u32(0)
		return
	}
	w.u32(1)
	w.u32(uint32(qsa.nGroups))
	w.u32(uint32(qsa.rawCount))
	w.i32(qsa.groupPos)
	idxDim := d.cfg.IndexerDim
	pooled, err := chunkDownloadView(d.be, qsa.pooled, []int{idxDim, qsa.nGroups})
	if err != nil {
		w.err = err
		return
	}
	w.f32s(pooled)
	pos, err := chunkDownloadView(d.be, qsa.pooledPos, []int{qsa.nGroups})
	if err != nil {
		w.err = err
		return
	}
	w.f32s(pos)
	raw, err := chunkDownloadView(d.be, qsa.raw, []int{d.cfg.CompressRatio(d.il), idxDim})
	if err != nil {
		w.err = err
		return
	}
	w.f32s(raw)
	superR := d.cfg.CompressRatio(d.il) * qwen4.QSASuperSize()
	w.u32(uint32(qsa.nSupers))
	w.u32(uint32(qsa.superRawCount))
	w.i32(qsa.superGroupPos)
	superPooled, err := chunkDownloadView(d.be, qsa.superPooled, []int{idxDim, qsa.nSupers})
	if err != nil {
		w.err = err
		return
	}
	w.f32s(superPooled)
	superPos, err := chunkDownloadView(d.be, qsa.superPos, []int{qsa.nSupers})
	if err != nil {
		w.err = err
		return
	}
	w.f32s(superPos)
	superRaw, err := chunkDownloadView(d.be, qsa.superRaw, []int{idxDim, superR})
	if err != nil {
		w.err = err
		return
	}
	w.f32s(superRaw)
}

func saveChunkGDN(w *chunkStateWriter, d *DeviceQwen4GDN) {
	if d.state == nil {
		w.err = fmt.Errorf("train: GDN chunk state is not initialised")
		return
	}
	st, err := d.be.Download(d.state)
	if err != nil {
		w.err = err
		return
	}
	w.f32s(st.F32)
	if d.convHist != nil {
		cv, err := d.be.Download(d.convHist)
		if err != nil {
			w.err = err
			return
		}
		w.f32s(cv.F32)
	} else {
		w.f32s(nil)
	}
}

func saveChunkPLE(w *chunkStateWriter, d *DevicePLE) {
	w.i32(d.prev[0])
	w.i32(d.prev[1])
	w.f32s(d.convHist)
}

// writeChunkStateBody writes the sequence length, layer table and all state
// records. It is shared by plain state files and training checkpoints.
func (m *DeviceQwen4Model) writeChunkStateBody(w *chunkStateWriter) error {
	seq, err := m.chunkSeqLen()
	if err != nil {
		return err
	}
	w.u32(uint32(seq))
	w.u32(uint32(len(m.layers)))
	hasMTP := 0
	if m.mtp != nil && m.MTPWeight > 0 {
		hasMTP = 1
	}
	w.u32(uint32(hasMTP))
	for _, l := range m.layers {
		kind := chunkKindNone
		switch {
		case l.attn != nil:
			kind = chunkKindAttn
		case l.gdn != nil:
			kind = chunkKindGDN
		}
		w.u32(uint32(kind))
		switch kind {
		case chunkKindAttn:
			saveChunkAttention(w, l.attn)
		case chunkKindGDN:
			saveChunkGDN(w, l.gdn)
		}
		if l.ple != nil {
			w.u32(1)
			saveChunkPLE(w, l.ple)
		} else {
			w.u32(0)
		}
		if w.err != nil {
			return w.err
		}
	}
	if hasMTP == 1 {
		saveChunkAttention(w, m.mtp.attn)
	}
	return w.err
}

// SaveChunkState streams the current chunk state to path. The state is only
// meaningful at a graph-chunk boundary (all attention caches have the same
// length), which is exactly where the chunked trainer checkpoints.
func (m *DeviceQwen4Model) SaveChunkState(path string) error {
	aw, err := fsutil.Create(path)
	if err != nil {
		return err
	}
	w := &chunkStateWriter{w: aw}
	w.bytes([]byte(qwen4ChunkStateMagic))
	w.u32(qwen4ChunkStateVersion)
	if err := m.writeChunkStateBody(w); err != nil {
		aw.Abort()
		return err
	}
	return aw.Commit()
}

// SaveChunkCheckpoint writes chunk state together with the stream-training
// position. The paired device checkpoint (adapters and optimizer) supplies the
// step counter; this file supplies the in-example resume offset.
func (m *DeviceQwen4Model) SaveChunkCheckpoint(path string, meta ChunkTrainMeta) error {
	aw, err := fsutil.Create(path)
	if err != nil {
		return err
	}
	w := &chunkStateWriter{w: aw}
	w.bytes([]byte(qwen4ChunkTrainingMagic))
	w.u32(qwen4ChunkTrainingVersion)
	w.u32(uint32(meta.Step))
	w.u32(uint32(meta.Example))
	w.u32(uint32(meta.Offset))
	if err := m.writeChunkStateBody(w); err != nil {
		aw.Abort()
		return err
	}
	return aw.Commit()
}

func loadChunkAttention(r *chunkStateReader, d *DeviceQwen4Attention, graphT, maxSeq int) error {
	kvLen := int(r.u32())
	cacheKind := r.u32()
	hd, nKV := d.cfg.HeadDim, d.cfg.NHeadKV
	if kvLen < 0 {
		return fmt.Errorf("train: negative chunk KV length %d", kvLen)
	}
	capacity := kvLen
	if maxSeq > capacity {
		capacity = maxSeq
	}
	if capacity <= 0 {
		capacity = graphT
	}
	d.SetChunked(true)
	var k, v []float32
	switch cacheKind {
	case 0, 1:
		k = r.f32s()
		v = r.f32s()
		if r.err == nil && (len(k) != hd*nKV*kvLen || len(v) != hd*nKV*kvLen) {
			return fmt.Errorf("train: attention cache size %d/%d for kvLen %d", len(k), len(v), kvLen)
		}
	case 2:
		kv, ok := d.be.(compute.Qwen4KVBackend)
		if !ok {
			return fmt.Errorf("train: backend lacks Qwen4KVBackend")
		}
		if (hd*nKV)%32 != 0 {
			return fmt.Errorf("train: q8_0 chunk state needs headDim*nHeadKV %% 32")
		}
		d.SetHostKV(false)
		d.SetKVQuant(quant.TypeQ8_0)
		if err := d.SetChunkCapacity(capacity); err != nil {
			return err
		}
		total := kvLen * nKV * (hd / 32) * 34
		r.kvCacheInto(kv, d.kCache, total)
		r.kvCacheInto(kv, d.vCache, total)
		if r.err != nil {
			return r.err
		}
	case 3:
		if (hd*nKV)%32 != 0 {
			return fmt.Errorf("train: q8_0 chunk state needs headDim*nHeadKV %% 32")
		}
		d.SetKVQuant(quant.TypeQ8_0)
		d.SetHostKV(true)
		if err := d.SetChunkCapacity(capacity); err != nil {
			return err
		}
		total := kvLen * hostKVRowBytes(hd, nKV)
		r.blobInto(d.kHost.raw, total)
		r.blobInto(d.vHost.raw, total)
		if r.err != nil {
			return r.err
		}
	default:
		return fmt.Errorf("train: unknown KV cache kind %d", cacheKind)
	}
	hasQSA := r.u32() == 1
	var nGroups, rawCount int
	var groupPos int32
	var pooled, pooledPos, raw []float32
	if hasQSA {
		nGroups = int(r.u32())
		rawCount = int(r.u32())
		groupPos = r.i32()
		idxDim := d.cfg.IndexerDim
		pooled = r.f32s()
		if len(pooled) != idxDim*nGroups {
			return fmt.Errorf("train: QSA pooled state size %d, want %d", len(pooled), idxDim*nGroups)
		}
		pooledPos = r.f32s()
		if len(pooledPos) != nGroups {
			return fmt.Errorf("train: QSA pooled position size %d, want %d", len(pooledPos), nGroups)
		}
		raw = r.f32s()
		if len(raw) != idxDim*d.cfg.CompressRatio(d.il) {
			return fmt.Errorf("train: QSA raw state size %d", len(raw))
		}
	}
	var nSupers, superRawCount int
	var superGroupPos int32
	var superPooled, superPos, superRaw []float32
	superR := d.cfg.CompressRatio(d.il) * qwen4.QSASuperSize()
	if hasQSA {
		nSupers = int(r.u32())
		superRawCount = int(r.u32())
		superGroupPos = r.i32()
		superPooled = r.f32s()
		if len(superPooled) != d.cfg.IndexerDim*nSupers {
			return fmt.Errorf("train: QSA super pooled size %d", len(superPooled))
		}
		superPos = r.f32s()
		if len(superPos) != nSupers {
			return fmt.Errorf("train: QSA super position size %d", len(superPos))
		}
		superRaw = r.f32s()
		if len(superRaw) != d.cfg.IndexerDim*superR {
			return fmt.Errorf("train: QSA super raw size %d", len(superRaw))
		}
	}
	if r.err != nil {
		return r.err
	}
	switch cacheKind {
	case 0:
		d.SetHostKV(false)
		d.SetKVQuant(quant.TypeF32)
		if err := d.SetChunkCapacity(capacity); err != nil {
			return err
		}
		if kvLen > 0 {
			if err := chunkUploadView(d.be, d.kCache, []int{hd, nKV, kvLen}, k); err != nil {
				return err
			}
			if err := chunkUploadView(d.be, d.vCache, []int{hd, nKV, kvLen}, v); err != nil {
				return err
			}
		}
	case 1:
		d.SetKVQuant(quant.TypeF32)
		d.SetHostKV(true)
		if err := d.SetChunkCapacity(capacity); err != nil {
			return err
		}
		row := hd * nKV
		if len(d.kHost.f32) < row*kvLen || len(d.vHost.f32) < row*kvLen {
			return fmt.Errorf("train: host F32 KV cache is short for %d tokens", kvLen)
		}
		copy(d.kHost.f32[:row*kvLen], k[:row*kvLen])
		copy(d.vHost.f32[:row*kvLen], v[:row*kvLen])
	case 2, 3:
		// Allocated and filled before the QSA state was read.
	}
	d.kvLen = kvLen
	if !hasQSA {
		if d.qsa != nil {
			d.qsa.nGroups = 0
			d.qsa.rawCount = 0
			d.qsa.groupPos = 0
		}
		return nil
	}
	idxDim, nIdx := d.cfg.IndexerDim, d.cfg.IndexerNHead
	rv := d.cfg.CompressRatio(d.il)
	block := qwen4.QSABlockSize()
	budget := d.cfg.IndexerTopK / rv
	if budget <= 0 {
		budget = 1
	}
	if err := d.ensureQSA(capacity, graphT, rv, block, budget, idxDim, nIdx, true); err != nil {
		return err
	}
	if nGroups > d.qsa.capacity {
		return fmt.Errorf("train: QSA group count %d exceeds capacity %d", nGroups, d.qsa.capacity)
	}
	if err := chunkUploadView(d.be, d.qsa.pooled, []int{idxDim, nGroups}, pooled); err != nil {
		return err
	}
	if err := chunkUploadView(d.be, d.qsa.pooledPos, []int{nGroups}, pooledPos); err != nil {
		return err
	}
	if err := chunkUploadView(d.be, d.qsa.raw, []int{rv, idxDim}, raw); err != nil {
		return err
	}
	if nSupers > d.qsa.maxSupers {
		return fmt.Errorf("train: QSA super count %d exceeds capacity %d", nSupers, d.qsa.maxSupers)
	}
	if err := chunkUploadView(d.be, d.qsa.superPooled, []int{idxDim, nSupers}, superPooled); err != nil {
		return err
	}
	if err := chunkUploadView(d.be, d.qsa.superPos, []int{nSupers}, superPos); err != nil {
		return err
	}
	if err := chunkUploadView(d.be, d.qsa.superRaw, []int{idxDim, superR}, superRaw); err != nil {
		return err
	}
	d.qsa.nGroups = nGroups
	d.qsa.rawCount = rawCount
	d.qsa.groupPos = groupPos
	d.qsa.nSupers = nSupers
	d.qsa.superRawCount = superRawCount
	d.qsa.superGroupPos = superGroupPos
	return nil
}

func loadChunkGDN(r *chunkStateReader, d *DeviceQwen4GDN) error {
	state := r.f32s()
	conv := r.f32s()
	if r.err != nil {
		return r.err
	}
	d.SetChunked(true)
	if err := d.ensureChunkState(); err != nil {
		return err
	}
	headVDim := d.cfg.HeadVDim()
	nV := d.cfg.DtRank
	if len(state) != headVDim*headVDim*nV {
		return fmt.Errorf("train: GDN state size %d, want %d", len(state), headVDim*headVDim*nV)
	}
	if err := uploadInto(d.be, d.state, &compute.Tensor{Dims: []int{headVDim, headVDim, nV}, F32: state}); err != nil {
		return err
	}
	dims := d.cfg.DConv - 1
	if dims > 0 {
		if len(conv) != dims*d.cfg.ConvDim() {
			return fmt.Errorf("train: GDN conv state size %d, want %d", len(conv), dims*d.cfg.ConvDim())
		}
		if err := uploadInto(d.be, d.convHist, &compute.Tensor{Dims: []int{dims, d.cfg.ConvDim()}, F32: conv}); err != nil {
			return err
		}
	} else if len(conv) != 0 {
		return fmt.Errorf("train: unexpected GDN conv state %d", len(conv))
	}
	return nil
}

func loadChunkPLE(r *chunkStateReader, d *DevicePLE) error {
	p0 := r.i32()
	p1 := r.i32()
	conv := r.f32s()
	if r.err != nil {
		return r.err
	}
	if len(conv) != d.hist*d.channels {
		return fmt.Errorf("train: PLE conv state size %d, want %d", len(conv), d.hist*d.channels)
	}
	d.SetChunked(true)
	d.prev[0], d.prev[1] = p0, p1
	copy(d.convHist, conv)
	return nil
}

// readChunkStateBody restores the sequence/ layer table written by
// writeChunkStateBody and returns the saved prefix length.
func (m *DeviceQwen4Model) readChunkStateBody(r *chunkStateReader, maxSeq int) (int, error) {
	seq := int(r.u32())
	nLayers := int(r.u32())
	hasMTP := r.u32() == 1
	if r.err != nil {
		return 0, r.err
	}
	if nLayers != len(m.layers) {
		return 0, fmt.Errorf("train: chunk state has %d layers, model has %d", nLayers, len(m.layers))
	}
	if maxSeq > 0 && maxSeq < seq {
		return 0, fmt.Errorf("train: chunk state prefix %d exceeds max sequence %d", seq, maxSeq)
	}
	for i, l := range m.layers {
		kind := int(r.u32())
		if r.err != nil {
			return 0, r.err
		}
		switch kind {
		case chunkKindAttn:
			if l.attn == nil {
				return 0, fmt.Errorf("train: chunk state layer %d is attention, model is not", i)
			}
			if err := loadChunkAttention(r, l.attn, m.graphT, maxSeq); err != nil {
				return 0, fmt.Errorf("train: layer %d attention state: %w", i, err)
			}
		case chunkKindGDN:
			if l.gdn == nil {
				return 0, fmt.Errorf("train: chunk state layer %d is GDN, model is not", i)
			}
			if err := loadChunkGDN(r, l.gdn); err != nil {
				return 0, fmt.Errorf("train: layer %d GDN state: %w", i, err)
			}
		case chunkKindNone:
			if l.attn != nil || l.gdn != nil {
				return 0, fmt.Errorf("train: chunk state layer %d is empty, model is not", i)
			}
		default:
			return 0, fmt.Errorf("train: unknown chunk layer kind %d", kind)
		}
		hasPLE := r.u32() == 1
		if hasPLE {
			if l.ple == nil {
				return 0, fmt.Errorf("train: chunk state layer %d has PLE state, model does not", i)
			}
			if err := loadChunkPLE(r, l.ple); err != nil {
				return 0, fmt.Errorf("train: layer %d PLE state: %w", i, err)
			}
		} else if l.ple != nil {
			return 0, fmt.Errorf("train: chunk state layer %d is missing PLE state", i)
		}
		if r.err != nil {
			return 0, r.err
		}
	}
	if hasMTP {
		if m.mtp == nil || m.mtp.attn == nil {
			return 0, fmt.Errorf("train: chunk state has MTP, model does not")
		}
		if err := loadChunkAttention(r, m.mtp.attn, m.graphT, maxSeq); err != nil {
			return 0, fmt.Errorf("train: MTP attention state: %w", err)
		}
	} else if m.mtp != nil && m.MTPWeight > 0 {
		return 0, fmt.Errorf("train: model has MTP but chunk state does not")
	}
	if r.err != nil {
		return 0, r.err
	}
	return seq, nil
}

// LoadChunkState restores a state saved by SaveChunkState. maxSeq optionally
// reserves the full sequence length so the KV cache and QSA pool do not have to
// grow (and reset) mid-continuation. Pass 0 to use the saved prefix length.
func (m *DeviceQwen4Model) LoadChunkState(path string) error {
	return m.LoadChunkStateFor(path, 0)
}

// LoadChunkStateFor restores chunk state and reserves capacity for maxSeq
// tokens. The saved prefix is also used as the automatic ForwardBackward resume
// offset. The model must have chunked training enabled.
func (m *DeviceQwen4Model) LoadChunkStateFor(path string, maxSeq int) error {
	if m.ChunkSize <= 0 {
		return fmt.Errorf("train: chunked training is disabled")
	}
	seq, err := m.loadChunkStateHeader(path, maxSeq)
	if err != nil {
		return err
	}
	m.chunkResumeAt = seq
	return nil
}

func (m *DeviceQwen4Model) loadChunkStateHeader(path string, maxSeq int) (int, error) {
	if m.ChunkSize <= 0 {
		return 0, fmt.Errorf("train: chunked training is disabled")
	}
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 4<<20)
	r := &chunkStateReader{r: br}
	magic := make([]byte, len(qwen4ChunkStateMagic))
	r.read(magic)
	if r.err != nil {
		return 0, r.err
	}
	if string(magic) != qwen4ChunkStateMagic {
		return 0, fmt.Errorf("train: not a Qwen4 chunk state file")
	}
	version := r.u32()
	if r.err != nil {
		return 0, r.err
	}
	if version != qwen4ChunkStateVersion {
		return 0, fmt.Errorf("train: unknown chunk state version %d (want %d)", version, qwen4ChunkStateVersion)
	}
	return m.readChunkStateBody(r, maxSeq)
}

// LoadChunkCheckpointFor restores a combined state/position checkpoint written
// by SaveChunkCheckpoint. It does not install the automatic ForwardBackward
// resume offset; long-context streaming uses the returned metadata explicitly.
func (m *DeviceQwen4Model) LoadChunkCheckpointFor(path string, maxSeq int) (ChunkTrainMeta, error) {
	f, err := os.Open(path)
	if err != nil {
		return ChunkTrainMeta{}, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 4<<20)
	r := &chunkStateReader{r: br}
	magic := make([]byte, len(qwen4ChunkTrainingMagic))
	r.read(magic)
	if r.err != nil {
		return ChunkTrainMeta{}, r.err
	}
	if string(magic) != qwen4ChunkTrainingMagic {
		return ChunkTrainMeta{}, fmt.Errorf("train: not a Qwen4 chunk training file")
	}
	version := r.u32()
	meta := ChunkTrainMeta{
		Step:    int(r.u32()),
		Example: int(r.u32()),
		Offset:  int(r.u32()),
	}
	if r.err != nil {
		return ChunkTrainMeta{}, r.err
	}
	if version != qwen4ChunkTrainingVersion {
		return ChunkTrainMeta{}, fmt.Errorf("train: unknown chunk training version %d (want %d)", version, qwen4ChunkTrainingVersion)
	}
	if _, err := m.readChunkStateBody(r, maxSeq); err != nil {
		return ChunkTrainMeta{}, err
	}
	return meta, nil
}
