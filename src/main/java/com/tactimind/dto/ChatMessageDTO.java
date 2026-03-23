package com.tactimind.dto;

import lombok.Builder;
import lombok.Data;
import java.time.LocalDateTime;

@Data
@Builder
public class ChatMessageDTO {
    private Long id;
    private String role;
    private String content;
    private Boolean hasChart;
    private LocalDateTime createdAt;
}
