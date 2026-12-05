package dataset

import (
	"fmt"
	"strings"
)

const qwen4Tools = "# Tools\n\n" +
	"You may call one or more functions to assist with the user query.\n\n" +
	"You are provided with function signatures within <tools></tools> XML tags:\n" +
	"<tools>\n"

const qwen4ToolsSuffix = "</tools>\n\n" +
	"If you choose to call a function, use exactly this format:\n" +
	"<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n" +
	"{parameter-value}\n</parameter>\n</function>\n</tool_call>"

// qwen4Effort maps the render options to the Qwen4 template's reasoning-effort
// values (xhigh, high, low, off).
func qwen4Effort(opt RenderOptions) (string, error) {
	if !opt.EnableThinking {
		return "off", nil
	}
	switch opt.ReasoningEffort {
	case "", "medium", "high":
		return "high", nil
	case "xhigh", "low", "off":
		return opt.ReasoningEffort, nil
	default:
		return "", fmt.Errorf("dataset: unexpected reasoning effort %q", opt.ReasoningEffort)
	}
}

// renderQwen4Segments ports the Qwen4 GGUF chat template. Assistant content is
// emitted as loss-enabled segments; system, user and tool content is context.
func renderQwen4Segments(msgs []ChatMessage, opt RenderOptions) ([]Segment, error) {
	if len(msgs) == 0 {
		return nil, fmt.Errorf("dataset: no messages")
	}
	effort, err := qwen4Effort(opt)
	if err != nil {
		return nil, err
	}
	numSys, mergedSystem := mergeLeadingSystem(msgs)
	lastQuery, err := lastQueryIndex(msgs)
	if err != nil {
		return nil, err
	}
	var segs []Segment
	emit := func(loss bool, text string) {
		if text != "" {
			segs = append(segs, Segment{Text: text, Loss: loss})
		}
	}

	var sys strings.Builder
	sys.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".")
	if len(opt.Tools) > 0 {
		sys.WriteString("\n\n")
		sys.WriteString(qwen4Tools)
		for _, tool := range opt.Tools {
			sys.WriteString(renderTool(tool) + "\n")
		}
		sys.WriteString(qwen4ToolsSuffix)
	}
	if mergedSystem != "" {
		sys.WriteString("\n\n" + mergedSystem)
	}
	sys.WriteString("<|im_end|>\n")
	emit(false, sys.String())

	for i := numSys; i < len(msgs); i++ {
		msg := &msgs[i]
		content := strings.TrimSpace(msg.Content)
		switch msg.Role {
		case "system", "developer":
			emit(false, "<|im_start|>system\n"+content+"<|im_end|>\n")
		case "user":
			emit(false, "<|im_start|>user\n"+content+"<|im_end|>\n")
		case "assistant":
			reasoning := strings.TrimSpace(msg.ReasoningContent)
			if !opt.PreserveThinking && i < lastQuery {
				reasoning = ""
			}
			var b strings.Builder
			b.WriteString("<|im_start|>assistant\n<think>" + reasoning + "</think>" + content)
			if len(msg.ToolCalls) > 0 {
				b.WriteString(renderQwen4ToolCalls(msg.ToolCalls))
			}
			b.WriteString("<|im_end|>\n")
			emit(true, b.String())
		case "tool":
			emit(false, "<|im_start|>tool\n"+content+"\n<|im_end|>\n")
		default:
			return nil, fmt.Errorf("dataset: unexpected message role %q", msg.Role)
		}
	}

	if opt.AddGenerationPrompt {
		if effort == "off" {
			emit(false, "<|im_start|>assistant\n<think></think>")
		} else {
			emit(false, "<|im_start|>assistant\n<think>")
		}
	}
	return segs, nil
}

func renderQwen4ToolCalls(calls []ToolCall) string {
	var b strings.Builder
	for _, tc := range calls {
		fn := tc.Function
		if fn.Name == "" {
			continue
		}
		b.WriteString("<tool_call>\n<function=" + fn.Name + ">\n")
		params, err := orderedArgs(fn.Arguments)
		if err == nil {
			for _, p := range params {
				b.WriteString("<parameter=" + p.key + ">\n" + p.val + "\n</parameter>\n")
			}
		}
		b.WriteString("</function>\n</tool_call>")
	}
	return b.String()
}
