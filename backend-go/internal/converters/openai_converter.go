package converters

import (
	"strings"

	"github.com/BenedictKing/ccx/internal/session"
	"github.com/BenedictKing/ccx/internal/types"
)

// ============== OpenAI Chat Completions 转换器 ==============

// OpenAIChatConverter 实现 Responses → OpenAI Chat Completions 转换
type OpenAIChatConverter struct{}

// ToProviderRequest 将 Responses 请求转换为 OpenAI Chat Completions 格式
func (c *OpenAIChatConverter) ToProviderRequest(sess *session.Session, req *types.ResponsesRequest) (interface{}, error) {
	// 转换 messages
	messages, err := ResponsesToOpenAIChatMessages(sess, req.Input, req.Instructions)
	if err != nil {
		return nil, err
	}

	// Strips image_url content blocks from all messages except the last user message.
	// Upstreams like xfyun/xunfei Qwen MaaS reject multi-turn requests that contain
	// images in historical messages (error code 10045 "image error").
	messages = stripImagesFromHistory(messages)

	// 构建 OpenAI 请求
	openaiReq := map[string]interface{}{
		"model":    req.Model,
		"messages": messages,
		"stream":   req.Stream,
	}

	// 复制其他参数
	if req.MaxTokens > 0 {
		openaiReq["max_tokens"] = req.MaxTokens
	}
	if req.Temperature > 0 {
		openaiReq["temperature"] = req.Temperature
	}
	if req.TopP > 0 {
		openaiReq["top_p"] = req.TopP
	}
	if req.FrequencyPenalty != 0 {
		openaiReq["frequency_penalty"] = req.FrequencyPenalty
	}
	if req.PresencePenalty != 0 {
		openaiReq["presence_penalty"] = req.PresencePenalty
	}
	if req.Stop != nil {
		openaiReq["stop"] = req.Stop
	}
	if req.User != "" {
		openaiReq["user"] = req.User
	}
	if req.StreamOptions != nil {
		openaiReq["stream_options"] = req.StreamOptions
	}

	// Tools conversion with Codex custom tool support.
	codexEnabled := false
	if req.TransformerMetadata != nil {
		if v, ok := req.TransformerMetadata["codex_tool_compat_enabled"].(bool); ok {
			codexEnabled = v
		}
	}
	var codexToolCtx CodexToolContext
	if codexEnabled {
		codexToolCtx = BuildCodexToolContextFromRaw(req.RawTools)
	}
	if len(req.RawTools) > 0 {
		if codexEnabled {
			if tools := responsesRawToolsToOpenAIWithContext(req.RawTools, codexToolCtx); len(tools) > 0 {
				openaiReq["tools"] = tools
			}
		} else if tools := responsesRawToolsToOpenAI(req.RawTools); len(tools) > 0 {
			openaiReq["tools"] = tools
		}
	} else if len(req.Tools) > 0 {
		if codexEnabled {
			if tools := responsesToolsToOpenAIWithContext(req.Tools, codexToolCtx); len(tools) > 0 {
				openaiReq["tools"] = tools
			}
		} else if tools := responsesToolsToOpenAI(req.Tools); len(tools) > 0 {
			openaiReq["tools"] = tools
		}
	}
	if req.ToolChoice != nil {
		if _, hasTools := openaiReq["tools"]; hasTools {
			if codexEnabled {
				if converted := ConvertToolChoiceForCodex(req.ToolChoice, codexToolCtx); converted != nil {
					openaiReq["tool_choice"] = converted
				} else {
					openaiReq["tool_choice"] = req.ToolChoice
				}
			} else {
				openaiReq["tool_choice"] = req.ToolChoice
			}
		}
	}
	if req.ParallelToolCalls != nil {
		if _, hasTools := openaiReq["tools"]; hasTools {
			openaiReq["parallel_tool_calls"] = *req.ParallelToolCalls
		}
	}

	// Store CodexToolContext in TransformerMetadata for response conversion.
	if codexToolCtx.HasCustomTools {
		if req.TransformerMetadata == nil {
			req.TransformerMetadata = make(map[string]interface{})
		}
		req.TransformerMetadata["codex_tool_context"] = codexToolCtx
	}

	return openaiReq, nil
}

// FromProviderResponse 将 OpenAI Chat 响应转换为 Responses 格式
func (c *OpenAIChatConverter) FromProviderResponse(resp map[string]interface{}, sessionID string) (*types.ResponsesResponse, error) {
	return OpenAIChatResponseToResponses(resp, sessionID)
}

// GetProviderName 获取上游服务名称
func (c *OpenAIChatConverter) GetProviderName() string {
	return "OpenAI Chat Completions"
}

// ============== OpenAI Completions 转换器 ==============

// OpenAICompletionsConverter 实现 Responses → OpenAI Completions 转换
type OpenAICompletionsConverter struct{}

// ToProviderRequest 将 Responses 请求转换为 OpenAI Completions 格式
func (c *OpenAICompletionsConverter) ToProviderRequest(sess *session.Session, req *types.ResponsesRequest) (interface{}, error) {
	// 提取纯文本（Completions API 不支持 messages）
	prompt, err := ExtractTextFromResponses(sess, req.Input)
	if err != nil {
		return nil, err
	}

	// 如果有 instructions，添加到 prompt 前面
	if req.Instructions != "" {
		prompt = req.Instructions + "\n\n" + prompt
	}

	// 构建 OpenAI Completions 请求
	completionsReq := map[string]interface{}{
		"model":  req.Model,
		"prompt": prompt,
		"stream": req.Stream,
	}

	// 复制其他参数
	if req.MaxTokens > 0 {
		completionsReq["max_tokens"] = req.MaxTokens
	}
	if req.Temperature > 0 {
		completionsReq["temperature"] = req.Temperature
	}
	if req.TopP > 0 {
		completionsReq["top_p"] = req.TopP
	}
	if req.FrequencyPenalty != 0 {
		completionsReq["frequency_penalty"] = req.FrequencyPenalty
	}
	if req.PresencePenalty != 0 {
		completionsReq["presence_penalty"] = req.PresencePenalty
	}
	if req.Stop != nil {
		completionsReq["stop"] = req.Stop
	}
	if req.User != "" {
		completionsReq["user"] = req.User
	}

	return completionsReq, nil
}

// FromProviderResponse 将 OpenAI Completions 响应转换为 Responses 格式
func (c *OpenAICompletionsConverter) FromProviderResponse(resp map[string]interface{}, sessionID string) (*types.ResponsesResponse, error) {
	return OpenAICompletionsResponseToResponses(resp, sessionID)
}

// GetProviderName 获取上游服务名称
func (c *OpenAICompletionsConverter) GetProviderName() string {
	return "OpenAI Completions"
}

// stripImagesFromHistory strips image_url content blocks from all messages
// except the last user message. This prevents upstreams that don't support
// multi-turn image conversations from rejecting requests with "image error".
func stripImagesFromHistory(messages []map[string]interface{}) []map[string]interface{} {
	if len(messages) <= 1 {
		return messages
	}

	// Find the last user message index
	lastUserIdx := -1
	for i := len(messages) - 1; i >= 0; i-- {
		role, _ := messages[i]["role"].(string)
		if role == "user" {
			lastUserIdx = i
			break
		}
	}
	if lastUserIdx < 0 {
		return messages
	}

	// Strip image_url blocks from all messages except the last user message
	for i := range messages {
		if i == lastUserIdx {
			continue
		}
		messages[i] = stripImageContent(messages[i])
	}
	return messages
}

// stripImageContent removes image_url content blocks from a single message.
func stripImageContent(msg map[string]interface{}) map[string]interface{} {
	content, ok := msg["content"]
	if !ok {
		return msg
	}

	switch c := content.(type) {
	case []interface{}:
		filtered := make([]interface{}, 0, len(c))
		for _, part := range c {
			partMap, ok := part.(map[string]interface{})
			if !ok {
				filtered = append(filtered, part)
				continue
			}
			partType, _ := partMap["type"].(string)
			if partType == "image_url" {
				continue // strip image blocks
			}
			filtered = append(filtered, part)
		}
		// If all content was stripped and the message was a user message,
		// add a placeholder text to avoid empty content
		if len(filtered) == 0 {
			role, _ := msg["role"].(string)
			if role == "user" {
				filtered = append(filtered, map[string]interface{}{
					"type": "text",
					"text": "[image removed from history]",
				})
			}
		}
		msg["content"] = filtered
	case []map[string]interface{}:
		filtered := make([]map[string]interface{}, 0, len(c))
		for _, part := range c {
			partType, _ := part["type"].(string)
			if partType == "image_url" {
				continue
			}
			filtered = append(filtered, part)
		}
		if len(filtered) == 0 {
			role, _ := msg["role"].(string)
			if role == "user" {
				filtered = append(filtered, map[string]interface{}{
					"type": "text",
					"text": "[image removed from history]",
				})
			}
		}
		msg["content"] = filtered
	}
	return msg
}

// ConvertImageURLToMarkdown 将 providerReq["messages"] 中的 image_url content block
// 转换为 markdown 图片语法嵌入 text content 中。
// 用于兼容不支持 OpenAI image_url 格式的上游（如讯飞星辰 MaaS）。
// 只有当上游配置了 visionFormat: "markdown" 时才应调用。
func ConvertImageURLToMarkdown(reqMap map[string]interface{}) map[string]interface{} {
	messages, ok := reqMap["messages"].([]interface{})
	if !ok {
		return reqMap
	}

	for i, msg := range messages {
		msgMap, ok := msg.(map[string]interface{})
		if !ok {
			continue
		}
		content, ok := msgMap["content"]
		if !ok {
			continue
		}
		contentArr, ok := content.([]interface{})
		if !ok {
			continue
		}

		var parts []string
		hasImage := false

		for _, block := range contentArr {
			blockMap, ok := block.(map[string]interface{})
			if !ok {
				continue
			}
			blockType, _ := blockMap["type"].(string)

			switch blockType {
			case "text":
				if text, ok := blockMap["text"].(string); ok {
					parts = append(parts, text)
				}
			case "image_url":
				hasImage = true
				if imgObj, ok := blockMap["image_url"].(map[string]interface{}); ok {
					if url, ok := imgObj["url"].(string); ok && url != "" {
						parts = append(parts, "\n\n![]("+url+")\n\n")
					}
				}
			}
		}

		if hasImage {
			newMsg := make(map[string]interface{})
			for k, v := range msgMap {
				if k == "content" {
					newMsg[k] = strings.Join(parts, "\n")
				} else {
					newMsg[k] = v
				}
			}
			messages[i] = newMsg
		}
	}

	reqMap["messages"] = messages
	return reqMap
}