package com.tactimind.service;

import com.tactimind.dto.ChatMessageDTO;
import com.tactimind.model.ChatMessage;
import com.tactimind.model.User;
import com.tactimind.repository.ChatMessageRepository;
import com.tactimind.repository.UserRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.List;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class ChatService {

    private final ChatMessageRepository chatMessageRepository;
    private final UserRepository userRepository;

    @Transactional
    public ChatMessageDTO sendMessage(String messageContent) {
        User user = getCurrentUser();

        // 1. Save User Message
        ChatMessage userMessage = ChatMessage.builder()
                .userId(user.getId())
                .role("USER")
                .content(messageContent)
                .hasChart(false)
                .createdAt(LocalDateTime.now())
                .build();
        chatMessageRepository.save(userMessage);

        // 2. Generate Simulated AI Response
        String aiResponse = generateRuleBasedResponse(messageContent.toLowerCase());
        boolean hasChart = aiResponse.contains("chart"); // simple flag trigger

        ChatMessage assistantMessage = ChatMessage.builder()
                .userId(user.getId())
                .role("ASSISTANT")
                .content(aiResponse)
                .hasChart(hasChart)
                .createdAt(LocalDateTime.now().plusSeconds(1)) // slightly after user
                .build();
        
        assistantMessage = chatMessageRepository.save(assistantMessage);

        return mapToDTO(assistantMessage);
    }

    public List<ChatMessageDTO> getHistory() {
        return chatMessageRepository.findByUserIdOrderByCreatedAtAsc(getCurrentUser().getId())
                .stream()
                .map(this::mapToDTO)
                .collect(Collectors.toList());
    }

    @Transactional
    public void clearHistory() {
        chatMessageRepository.deleteByUserId(getCurrentUser().getId());
    }

    private User getCurrentUser() {
        String email = SecurityContextHolder.getContext().getAuthentication().getName();
        return userRepository.findByEmail(email)
                .orElseThrow(() -> new RuntimeException("User not found"));
    }

    private String generateRuleBasedResponse(String input) {
        if (input.contains("formation") || input.contains("tactic")) {
            return "Based on the opponent's high pressing style, I recommend switching to a 4-2-3-1 formation to solidify the midfield. I've attached a tactical chart for reference.";
        } else if (input.contains("player") || input.contains("mbappe")) {
            return "Mbappe has an xG of 1.8 recently and is performing exceptionally well on the left wing. You should ensure balls are fed to him early during transitions.";
        } else if (input.contains("scout") || input.contains("sign")) {
            return "Looking at trending targets, Lamine Yamal (16) from Barcelona and Jude Bellingham (20) from Real Madrid are highly recommended for your long-term project.";
        } else {
            return "I am the TactiMind AI Assistant. You can ask me about tactical formations, player statistics, or scouting recommendations.";
        }
    }

    private ChatMessageDTO mapToDTO(ChatMessage message) {
        return ChatMessageDTO.builder()
                .id(message.getId())
                .role(message.getRole())
                .content(message.getContent())
                .hasChart(message.getHasChart())
                .createdAt(message.getCreatedAt())
                .build();
    }
}
