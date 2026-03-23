package com.tactimind.controller;

import com.tactimind.dto.ChatMessageDTO;
import com.tactimind.dto.ChatRequest;
import com.tactimind.service.ChatService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/chat")
@RequiredArgsConstructor
public class ChatController {

    private final ChatService chatService;

    @PostMapping("/send")
    public ResponseEntity<ChatMessageDTO> sendMessage(@RequestBody ChatRequest request) {
        return ResponseEntity.ok(chatService.sendMessage(request.getMessage()));
    }

    @GetMapping("/history")
    public ResponseEntity<List<ChatMessageDTO>> getHistory() {
        return ResponseEntity.ok(chatService.getHistory());
    }

    @DeleteMapping("/history")
    public ResponseEntity<Void> clearHistory() {
        chatService.clearHistory();
        return ResponseEntity.ok().build();
    }
}
