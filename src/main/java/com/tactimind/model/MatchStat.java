package com.tactimind.model;

import com.fasterxml.jackson.annotation.JsonIgnore;
import jakarta.persistence.*;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@Entity
@Table(name = "match_stats")
public class MatchStat {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @OneToOne
    @JoinColumn(name = "match_id", nullable = false)
    @JsonIgnore
    private Match match;

    private Integer possession; // Percentage for home team
    private Double xG;          // Expected goals home vs whatever (or store as string "2.1 - 1.3")
    private Integer passes;     // Passes home vs away total "540 - 320" etc. Or we can use strings for simplicity.
    private String possessionStr; // e.g. "60% - 40%"
    private String xGStr;         // e.g. "2.4 - 1.1"
    private String passesStr;     // e.g. "542 - 398"
    private String pressingTimeStr; // e.g. "12m - 8m"
}
