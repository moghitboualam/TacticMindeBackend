package com.tactimind.dto;

import com.tactimind.model.EventType;
import com.tactimind.model.MatchStatus;
import lombok.Builder;
import lombok.Data;

import java.time.LocalDateTime;
import java.util.List;

@Data
@Builder
public class MatchDTO {
    private Long id;
    private String homeTeam;
    private String awayTeam;
    private LocalDateTime date;
    private MatchStatus status;
    private String score;
    
    // Stats
    private Integer possession;
    private Double xG;
    private Integer passes;
    private String possessionStr;
    private String xGStr;
    private String passesStr;
    private String pressingTimeStr;
    
    // Events
    private List<MatchEventDTO> events;

    @Data
    @Builder
    public static class MatchEventDTO {
        private Long id;
        private Integer minute;
        private EventType type;
        private String label;
        private String team;
    }
}
